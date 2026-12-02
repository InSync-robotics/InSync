"""SFT of the planner on the expert-replay traces: LoRA on the language model, loss on the target JSON only, merged
into a plain HF model for vLLM and RL. Supports Qwen/Qwen3.5-4B and google/gemma-4-E4B-it.

The trace pool is split by episode (3% of episodes held out). Each epoch is an independent weighted resample of the
pool (trace weight 1/T, x2 for informative cuts) of the pool's size. Thinking is disabled in the chat template.
  torchrun --nproc_per_node=<N> -m insync_eb.sft --data traces.jsonl --base <hf model> --out <dir> --bs 2 --accum <A>
Effective batch = N x --bs x --accum: 66 for the reported Qwen model (3 x 2 x 11), 64 for Gemma (8 x 2 x 4).
"""
import argparse
import glob
import json
import math
import os
import random

import torch
from PIL import Image

# Per model_type: LoRA excludes non-text towers; Gemma 4 trains with eager attention (sdpa gave NaN gradients under
# multi-rank DDP) and its merged save lacks the unused k/v projections of the KV-shared layers, which vLLM still loads.
MODEL_SETUP = {
    'qwen3_5': dict(lora_exclude=r'.*visual.*', attn=None, backfill=False),
    'gemma4': dict(lora_exclude=r'.*(vision_tower|audio_tower|embed_vision|embed_audio).*', attn='eager', backfill=True),
}


def backfill_from_base(base, out):
    """Copy every base-checkpoint tensor the merged checkpoint lacks."""
    from safetensors.torch import load_file, save_file
    from insync_eb.merge_fsdp_ckpt import add_missing
    files = glob.glob(os.path.join(out, '*.safetensors'))
    assert len(files) == 1, f'expected one merged safetensors file in {out}'
    merged = load_file(files[0])
    n = add_missing(merged, base)
    if n:
        save_file(merged, files[0], metadata={'format': 'pt'})
    print(f'backfilled {n} base tensors into {files[0]}')


def resolve_images(rows, data_path):
    """Point every row's `image` at an existing file (in place): as given if it exists (absolute, or from the working
    directory), else relative to the directory of `data_path`. A frame found nowhere stops the run before training."""
    data_dir = os.path.dirname(os.path.abspath(data_path))
    missing = []
    for r in rows:
        if not os.path.exists(r['image']):
            r['image'] = os.path.normpath(os.path.join(data_dir, r['image']))
            if not os.path.exists(r['image']):
                missing.append(r['image'])
    if missing:
        raise SystemExit(f'{data_path}: the frames of {len(missing)} of {len(rows)} rows were not found, e.g. {missing[0]} '
                         '(a relative path is looked up from the working directory, then next to --data). Released data: '
                         'extract frames_a.tar next to traces.jsonl.')


def render(proc, prompt, target=None):
    """Chat-template text of the generation prompt, or of prompt + target, with thinking disabled."""
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    gen = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    if target is None:
        return gen
    return proc.apply_chat_template(msgs + [{'role': 'assistant', 'content': [{'type': 'text', 'text': target}]}],
                                    add_generation_prompt=False, tokenize=False, enable_thinking=False)


def build_collate(proc):
    def ids(text, img):
        return proc(text=[text], images=[img], return_tensors='pt')['input_ids'][0]

    def collate(batch):
        texts = [render(proc, s['prompt'], s['target']) for s in batch]
        images = [Image.open(s['image']).convert('RGB') for s in batch]
        enc = proc(text=texts, images=[[im] for im in images], return_tensors='pt', padding=True)
        labels = enc['input_ids'].clone()
        for bi, s in enumerate(batch):
            prompt_ids = ids(render(proc, s['prompt']), images[bi])
            if not torch.equal(ids(texts[bi], images[bi])[:len(prompt_ids)], prompt_ids):
                raise RuntimeError('generation prompt is not a token prefix of prompt + target')
            labels[bi, :len(prompt_ids)] = -100
        labels[enc['attention_mask'] == 0] = -100
        enc['labels'] = labels
        return enc
    return collate


def target_loss(logits, labels, chunk=512):
    """Mean next-token cross-entropy over target tokens, in fp32 chunks."""
    lg, tgt = logits[:, :-1], labels[:, 1:]
    mask = tgt != -100
    total = lg.new_zeros((), dtype=torch.float32)
    for s in range(0, lg.shape[1], chunk):
        m = mask[:, s:s + chunk]
        if m.any():
            ce = torch.nn.functional.cross_entropy(lg[:, s:s + chunk].reshape(-1, lg.size(-1)).float(),
                                                   tgt[:, s:s + chunk].reshape(-1).clamp(min=0),
                                                   reduction='none').reshape(m.shape)
            total = total + (ce * m).sum()
    return total / mask.sum().clamp(min=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True,
                    help='traces.jsonl (insync_eb.traces, or the released file with frames_a/ next to it)')
    ap.add_argument('--base', required=True, help='Qwen/Qwen3.5-4B or google/gemma-4-E4B-it (local dir or hub id)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--bs', type=int, default=2, help='per-GPU batch')
    ap.add_argument('--accum', type=int, required=True,
                    help='gradient accumulation; effective batch = processes x --bs x --accum')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--holdout-frac', type=float, default=0.03, help='fraction of episodes held out')
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.data)]
    resolve_images(rows, args.data)   # a missing frame stops the run here, before any model library is loaded
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

    rng = random.Random(args.seed)
    tasks = sorted({r['task'] for r in rows})
    rng.shuffle(tasks)
    held = set(tasks[:int(len(tasks) * args.holdout_frac)])
    pool = [r for r in rows if r['task'] not in held]
    train = []
    for _ in range(args.epochs):
        train += rng.choices(pool, weights=[r['weight'] for r in pool], k=len(pool))
    print(f'pool {len(pool)} rows / {len(tasks) - len(held)} episodes -> {len(train)} samples; '
          f'holdout {len(rows) - len(pool)} rows / {len(held)} episodes')

    proc = AutoProcessor.from_pretrained(args.base)
    proc.tokenizer.padding_side = 'right'   # the collator masks the prompt as labels[:, :prompt_len]
    setup = MODEL_SETUP[AutoConfig.from_pretrained(args.base).model_type]
    kw = {'attn_implementation': setup['attn']} if setup['attn'] else {}
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, **kw)
    model.config.use_cache = False
    # DDP broadcasts rank 0's buffers by position; Gemma 4 registers its RoPE buffers in a hash-seed-dependent order.
    for m in model.modules():
        if len(m._buffers) > 1:
            items = sorted(m._buffers.items())
            m._buffers.clear()
            m._buffers.update(items)
    torch.manual_seed(args.seed)
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules='all-linear',
                                             exclude_modules=setup['lora_exclude'], task_type='CAUSAL_LM'))
    model.print_trainable_parameters()

    class TargetLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            labels = inputs.pop('labels')
            first = int((labels != -100).float().argmax(dim=1).min().item())
            keep = labels.shape[1] - max(first - 1, 0)
            out = model(**inputs, logits_to_keep=keep)
            loss = target_loss(out.logits, labels[:, -keep:])
            return (loss, out) if return_outputs else loss

    world = int(os.environ.get('WORLD_SIZE', '1'))
    max_steps = math.ceil(math.ceil(len(train) / (args.bs * world)) / args.accum)
    targs = TrainingArguments(
        output_dir=args.out + '_trainer', per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.accum,
        num_train_epochs=1, learning_rate=args.lr, lr_scheduler_type='cosine', warmup_steps=math.ceil(0.03 * max_steps),
        max_grad_norm=1.0, bf16=True, gradient_checkpointing=True, dataloader_num_workers=2,
        remove_unused_columns=False, logging_steps=20, save_strategy='no',
        report_to=['wandb'] if os.environ.get('WANDB_PROJECT') else 'none', seed=args.seed)
    trainer = TargetLossTrainer(model=model, args=targs, train_dataset=train, data_collator=build_collate(proc))
    trainer.train()
    if int(os.environ.get('RANK', '0')) == 0:
        model.save_pretrained(args.out + '_adapter')
        model.merge_and_unload().save_pretrained(args.out, safe_serialization=True)
        proc.save_pretrained(args.out)
        if setup['backfill']:
            backfill_from_base(args.base, args.out)
        print('merged ->', args.out)


if __name__ == '__main__':
    main()

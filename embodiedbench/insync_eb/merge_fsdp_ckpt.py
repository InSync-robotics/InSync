"""Merge a verl FSDP actor checkpoint into a HF model directory for vLLM (needed for Gemma 4; Qwen3.5 can also use
`python -m verl.model_merger merge --backend fsdp`, which fails on Gemma 4's replicated 0-dim buffers).

Each tensor is assembled from its placement (a DTensor sharded on dim d is concatenated along d; replicated tensors and
buffers come from rank 0). A tied lm_head is dropped, and with --base every base tensor the checkpoint lacks is copied
in (Gemma 4 E4B: the k/v projections of the KV-shared layers, unused but required by vLLM).
  python -m insync_eb.merge_fsdp_ckpt --ckpt <ckpts>/global_step_N/actor --out <dir> --base <SFT model dir>
"""
import argparse
import glob
import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def assemble(values):
    v0 = values[0]
    if hasattr(v0, 'to_local'):
        locs = [v.to_local() for v in values]
        pl = v0.placements[0]
        return torch.cat(locs, dim=pl.dim) if type(pl).__name__ == 'Shard' else locs[0]
    return v0


def add_missing(tensors, base):
    """Copy into `tensors` every tensor of the HF checkpoint `base` (local dir or hub id) that it lacks; returns how many."""
    if not os.path.isdir(base):
        from huggingface_hub import snapshot_download
        base = snapshot_download(base, allow_patterns=['*.safetensors'])
    files = glob.glob(os.path.join(base, '*.safetensors'))
    if not files:
        raise SystemExit(f'no *.safetensors in {base}')
    n = 0
    for f in files:
        with safe_open(f, 'pt') as h:
            for k in h.keys():
                if k not in tensors:
                    tensors[k] = h.get_tensor(k)
                    n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='<ckpts>/global_step_N/actor')
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', default=None, help='HF model (local dir or hub id) whose tensors fill anything the checkpoint lacks')
    ap.add_argument('--hf-from', default=None, help='take config/tokenizer files from this HF dir instead of the '
                    "checkpoint's huggingface/ (when the serving transformers is older than the training one)")
    a = ap.parse_args()
    files = glob.glob(os.path.join(a.ckpt, 'model_world_size_*_rank_*.pt'))
    world = int(re.search(r'world_size_(\d+)_', files[0]).group(1))
    sds = [torch.load(os.path.join(a.ckpt, f'model_world_size_{world}_rank_{r}.pt'), map_location='cpu',
                      weights_only=False) for r in range(world)]
    merged = {k: assemble([sd[k] for sd in sds]).to(torch.bfloat16).contiguous() for k in sds[0]}
    del sds
    hf = a.hf_from or os.path.join(a.ckpt, 'huggingface')
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(hf):   # side files only, never weights
        if os.path.isfile(os.path.join(hf, f)) and f.endswith(('.json', '.jinja', '.txt', '.model')) \
                and not f.endswith('.index.json'):
            shutil.copy(os.path.join(hf, f), a.out)
    cfg = json.load(open(os.path.join(hf, 'config.json')))
    if cfg.get('tie_word_embeddings', cfg.get('text_config', {}).get('tie_word_embeddings', False)):
        merged.pop('lm_head.weight', None)
    added = add_missing(merged, a.base) if a.base else 0
    save_file(merged, os.path.join(a.out, 'model.safetensors'), metadata={'format': 'pt'})
    print(f'merged {len(merged)} tensors from {world} ranks (+{added} from base) -> {a.out}')


if __name__ == '__main__':
    main()

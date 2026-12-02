# Training on EB-ALFRED

SFT, then RL with InSync or GRPO, of the Qwen3.5-4B and Gemma-4-E4B-it planners. Setup is in
[README.md](README.md#setup); run every command from `embodiedbench/` with `export PYTHONPATH=.`. Both models use the
same algorithm, reward and hyperparameters; `scripts/train_rl.sh` sources `configs/<model>.env`, and a value set on the
command line wins.

## How training works

```mermaid
flowchart LR
  subgraph T["train env: scripts/train_rl.sh (verl)"]
    direction TB
    A["FSDP actor<br/>planner"] -->|weights| V["vLLM<br/>rollouts"]
    V --> L["agent loop<br/>insync_eb/agent_loop.py"]
    L -->|"turns + rewards"| ADV["advantage over turns<br/>(INSYNC_CREDIT)"]
    ADV -->|"one optimizer step"| A
  end
  subgraph P["embench env: insync_eb.pool"]
    direction TB
    W["THOR workers<br/>EBAlfEnv"]
    VER["verifier.py<br/>R = S − λV"]
    W --> VER
  end
  L -->|"/reset, /step: plan JSON"| W
  W -->|"feedback + new frame"| L
  VER -->|"/close: reward, per-turn violations"| L
```

One training step:

1. Each prompt is an RL start state (an ALFRED-train episode prefix, replayed by a pool worker) and a group of 8
   rollouts. verl keeps sampling groups until it has 8 whose rewards are not all equal (DAPO filtering).
2. At each turn the planner, served by vLLM inside the trainer, writes a plan; the agent loop sends it to the pool
   (`/step`), which executes it until an action is rejected and returns the feedback and a new frame.
3. When the episode ends, `/close` returns the reward R = S − λV (task success minus λ times the inconsistencies the
   verifier found, at least 0.2 on success) and the violations of each turn.
4. The trainer splits each trajectory's advantage over its turns (`INSYNC_CREDIT`), takes one optimizer step, and syncs
   the weights to vLLM.

λ lives in the pool (`--lam`), so GRPO and InSync differ only in the reward the pool returns.

## Data

The released training data is the Hugging Face dataset [`insync-robotics/ebalfred-insync-data`](https://huggingface.co/datasets/insync-robotics/ebalfred-insync-data).
Download it to `$D` (not `./data`: importing EmbodiedBench creates a `data` symlink in the working directory):

```bash
hf download insync-robotics/ebalfred-insync-data --repo-type dataset --local-dir $D
```

| File | What |
|---|---|
| `traces.jsonl` | 19,819 SFT traces; `image` is relative to the file (`frames_a/<episode>/step_NNN.jpg`) |
| `frames_a.tar` | the frames of the traces: `tar -xf $D/frames_a.tar -C $D` |
| `buffer.jsonl` | 3,618 RL start states |
| `keep_states.jsonl` | states that `insync_eb.buffer --keep-states` carries over when the buffer is rebuilt |

Always (in `embench`). `$ALFRED` is a directory holding `oct21.json` and `json_2.1.0/train` side by side (in an
[ALFRED](https://github.com/askforalfred/alfred) checkout: `data/splits/oct21.json` and `data/json_2.1.0/train`):

```bash
python -m insync_eb.prepare_alfred --alfred $ALFRED --out plans.jsonl    # must report 6,574 translated plans
```

It writes stubs under `$ALFRED` and the replay split into EmbodiedBench's EB-ALFRED data directory; the pool replays
the start states through this split and refuses a buffer whose tasks do not match it.

Only to rebuild the traces and the buffer (in `embench`; `insync_eb.replay` renders with stock THOR physics, as the
released frames were). The files land in this directory with the released layout; point `$D` here afterwards.

```bash
for r in a b; do python -m insync_eb.replay --plans plans.jsonl --out frames_$r --workers 48 --displays 1.0,1.1,1.2,1.3; done
python -m insync_eb.traces --frames-a frames_a --frames-b frames_b --out traces.jsonl                    # 19,819 traces
python -m insync_eb.buffer --frames-a frames_a --frames-b frames_b --keep-states $D/keep_states.jsonl --out buffer.jsonl  # 3,618 states
```

## Commands

**1. SFT** (`serve`): the merged model goes to `--out`, the LoRA adapter to `<out>_adapter`. RL starts from the merged
model, which is also its KL reference. The base models are the revisions the reported models started from.

```bash
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir base_qwen
hf download google/gemma-4-E4B-it --revision ee0ef6023621cff504d758262d4e04895a5af4a2 --local-dir base_gemma
torchrun --nproc_per_node=3 -m insync_eb.sft --data $D/traces.jsonl --base base_qwen --out sft_qwen --bs 2 --accum 11
torchrun --nproc_per_node=8 -m insync_eb.sft --data $D/traces.jsonl --base base_gemma --out sft_gemma --bs 2 --accum 4
```

LoRA r=32, α=64, dropout 0.05, lr 1e-4 cosine with 3% warm-up, bf16. The effective batch is processes × `--bs` ×
`--accum`: 66 for the reported Qwen model, 64 for Gemma; on another number of GPUs, keep that product. The reported
models used the default `--epochs 2`: two weighted resamples of the trace pool, run as one Trainer epoch, with 3% of the
episodes held out. Gemma took about 1.8 h on 8×H100. A missing frame stops the run at start-up.

**2. RL parquet** (`embench`, once, for both models). Start a pool that renders frames, build the parquet from a second
shell once `curl localhost:18765/health` answers, then stop the pool:

```bash
python -m insync_eb.pool --buffer $D/buffer.jsonl --frames frames_rl --workers 45 --displays 1.1,1.2,1.3 --session-workers 0
python -m insync_eb.rl_dataset --buffer $D/buffer.jsonl --out rl_data/train.parquet
```

`train.parquet` holds 3,438 states; `train_val.parquet` holds the first 5% (180), kept out of training because verl
needs a val file, never evaluated. The parquet points into `frames_rl` by absolute paths: keep that directory.

**3. Training pool** (`embench`, on the trainer's node; it listens on 127.0.0.1:18765). `--lam 0.5` for InSync,
`--lam 0` for GRPO; the pool runs THOR with deterministic physics, as the evaluation does.

```bash
python -m insync_eb.pool --buffer $D/buffer.jsonl --frames frames_rl --workers 45 --displays 1.1,1.2,1.3 --lam 0.5
```

`/health` shows the workers, `lam` and `success_floor`. For both arms at once: a second pool with `--port 18766` on
other X screens, and `POOL_PORT=18766` for its trainer.

**4. RL** (`train`). `LAM` repeats the pool's `--lam`.

```bash
# Qwen3.5-4B, 150 steps, 4 GPUs; GRPO: a --lam 0 pool, LAM=0 and another OUT
LAM=0.5 MODEL_CFG=configs/qwen3.5-4b.env MODEL=sft_qwen DATA=rl_data OUT=runs/qwen_insync CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_rl.sh
# Gemma-4-E4B-it, 300 steps, 2 GPUs: steps 1-25 with the JSON grammar, then resumed without it
LAM=0.5 MODEL_CFG=configs/gemma-4-e4b.env MODEL=sft_gemma DATA=rl_data OUT=runs/gemma_insync CUDA_VISIBLE_DEVICES=0,1 STEPS=25 GUIDED_JSON=1 bash scripts/train_rl.sh
LAM=0.5 MODEL_CFG=configs/gemma-4-e4b.env MODEL=sft_gemma DATA=rl_data OUT=runs/gemma_insync CUDA_VISIBLE_DEVICES=0,1 bash scripts/train_rl.sh
```

8 start states × 8 rollouts per step, dynamic sampling, PPO clip 0.2, KL 0.03 (k3) to the SFT model, entropy 0.003,
8-bit AdamW lr 1e-6; at most 12 turns, 30 executed and 10 invalid actions per episode. Checkpoints (all kept, with
optimizer state) go to `$OUT/ckpts` every 10 steps and at each launch's last step; a rerun with the same `OUT` resumes.

**5. Merge** a checkpoint for evaluation (`train`):

```bash
python -m verl.model_merger merge --backend fsdp --local_dir runs/qwen_insync/ckpts/global_step_130/actor --target_dir qwen_insync_s130
python -m insync_eb.merge_fsdp_ckpt --ckpt runs/gemma_insync/ckpts/global_step_300/actor --out gemma_insync_s300 --base sft_gemma --hf-from sft_gemma
```

## Configuration

`scripts/train_rl.sh` reads these environment variables; `insync_eb.pool` takes command-line flags.

| Script | Setting | Default | Meaning |
|---|---|---|---|
| `scripts/train_rl.sh` | `MODEL_CFG` | required | per-model settings file, `configs/<model>.env` |
| | `MODEL`, `DATA`, `OUT` | required | SFT model directory; directory with the RL parquet files; output directory |
| | `CUDA_VISIBLE_DEVICES` | required | GPUs to train on |
| | `LAM` | required | λ in R = S − λV; must equal the pool's `--lam` |
| | `STEPS` | from `configs/<model>.env` | number of RL steps |
| | `GUIDED_JSON` | from `configs/<model>.env` | 1: JSON-grammar decoding in rollouts (Rollout and trainer log-probs, below) |
| | other model-specific settings | from `configs/<model>.env` | Settings that differ, below |
| | `INSYNC_CREDIT` | `turn` | how a trajectory's advantage is split over its turns (Credit over turns, below) |
| | `SAVE_FREQ` | 10 | save a checkpoint every N steps |
| | `POOL_PORT` | 18765 | port of the environment pool |
| | `ALLOW_DEAD_WORKERS` | 0 | 1: keep training on the pool's remaining simulators if some have died |
| | `WANDB_PROJECT` | unset | log to this Weights & Biases project |
| `insync_eb.pool` | `--lam` | 0.5 | λ (0 for GRPO) |
| | `--success-floor` | 0.2 | lowest reward a successful episode can get |
| | `--fmt-penalty` | 0.5 | penalty for an unparseable plan in single-turn rollouts |
| | `--workers` | 45 | number of AI2-THOR simulators |
| | `--displays` | `1.0` | X screens the simulators run on |
| | `--session-workers` | all | how many simulators run multi-turn episodes (the rest score single plans) |
| | `--port` | 18765 | port the pool listens on |

## Troubleshooting

- `train_rl.sh` refuses to start, with a message, when verl or vLLM is not patched; the pool has no live simulators, or
  has dead ones and `ALLOW_DEAD_WORKERS` is not 1; `LAM` differs from the pool's `--lam`; a resumed run changes `LAM`,
  `INSYNC_CREDIT` or `ROLLOUT` (saved in `$OUT/run_settings`); `GUIDED_JSON=1` is set without
  `configs/plan_schema.json`; or a new Gemma run does not set `GUIDED_JSON` (Gemma, below). It writes the
  pool's status to `$OUT/train.log`.
- During training, `training/rollout_actor_probs_pearson_corr` should read about 0.997 (Rollout and trainer log-probs, below), and
  `reward/pool_error/mean` should stay 0. An episode whose simulator fails is dropped (`trajectory dropped` in the log).
- Two processes on one X screen corrupt each other's frames: the pool, a second pool and each evaluation need their own
  screens.

## Settings that differ

| Setting | Qwen3.5-4B | Gemma-4-E4B-it | Why (Gemma) |
|---|---|---|---|
| RL steps (`STEPS`) | 150 (reported: step 130) | 300 (reported: step 300) | |
| GPUs in the commands above | 4 (vLLM TP 2) | 2 (vLLM TP 2) | |
| SFT batch (processes × `--bs` × `--accum`) | 66 (3 × 2 × 11) | 64 (8 × 2 × 4) | |
| SFT LoRA excludes | vision tower | vision and audio towers, `embed_vision`, `embed_audio` | LoRA covers the language model only |
| `ATTN_IMPL` | sdpa | eager | sdpa gives NaN gradients under multi-rank training |
| `USE_FUSED_KERNELS` | True | False | verl's generic fused forward skips Gemma's `final_logit_softcapping`: wrong actor log-probs |
| `FSDP_WRAP_CLS` | verl default | `Gemma4TextDecoderLayer` | with vision layers as FSDP units, a rank whose micro-batch has no image hangs the all-gather |
| `ROLLOUT_LOAD_FORMAT` | verl default | auto | verl's dummy init plus weight sync leaves Gemma's persistent buffers random inside vLLM |
| `ACTOR_OPTIM_OFFLOAD`, `VLLM_MEM_UTIL` | False, 0.16 | True, 0.15 | memory |
| `PAD_BUCKET` | unset | 128 | each pad token costs a row of 262k-vocab logits |
| `MAX_NUM_SEQS` | 24 | 32 | |
| Images sent to vLLM in rollouts | as tokenized | one placeholder per image (`_Gemma4Images` in `insync_eb/agent_loop.py`) | the prompt ids already hold each image expanded to 256 tokens; vLLM's Gemma 4 processor would expand it again |
| RL checkpoint merge | `verl.model_merger` | `insync_eb.merge_fsdp_ckpt` | Gemma, below |

## Gemma

- **transformers 5.19.0** in the train env (README.md, Setup, installs it as an override): Gemma 4's RoPE buffer-order fix is
  upstream from 5.19.0. With an older version, half the FSDP ranks get scrambled `*_inv_freq` buffers and compute
  wrong actor log-probs (Pearson 0.15-0.87 at step 1).
- **SFT.** `insync_eb/sft.py` picks the Gemma setup from `config.model_type`: eager attention, LoRA on the language
  model only, buffers sorted before DDP wraps the model, and the k/v projections of the KV-shared layers copied back
  from the base after the merge (unused, but vLLM refuses to load without them). About 1.8 h on 8×H100; 55.7 SR on
  EB-ALFRED.
- **RL in two phases on one `OUT`** (Commands, step 4): steps 1-25 with `STEPS=25 GUIDED_JSON=1`, then the
  same command without them resumes from the step-25 checkpoint to step 300. A new multi-turn Gemma `OUT` launched
  without `GUIDED_JSON` is refused; `GUIDED_JSON=0` trains without the grammar from step 1.
- **Merge.** `verl.model_merger` fails on Gemma 4's replicated 0-dim buffers. `merge_fsdp_ckpt` assembles each tensor
  from its placement, backfills the KV-shared k/v projections from `--base`, and takes the config files from
  `--hf-from`, a model the serve env's older transformers can read; both are the SFT model.

```bash
python -m insync_eb.merge_fsdp_ckpt --ckpt runs/gemma_insync/ckpts/global_step_300/actor --out gemma_insync_s300 \
  --base sft_gemma --hf-from sft_gemma
MODEL_DIR=gemma_insync_s300 OUT=eval/gemma_insync_s300 EB_ROOT=$EB_ROOT PYBIN=<embench>/bin/python \
  VLLM=<serve>/bin/vllm VLLM_GPUS=0,1 X_DISPLAYS=1.0 bash scripts/eval_alfred.sh
```

## Credit over turns

Each turn is one training row. `INSYNC_CREDIT` sets how a trajectory's advantage is split over its turns: `turn`
(default) charges the verifier's penalty to the turns it flagged, `episode` splits it evenly. Code: the
`ppo/v1/utils.py` part of `patches/verl-0.9.1.patch`; tests: `tests/test_advantage.py`.

## Training and evaluation episodes

- RL executes a plan by `action_name` (at most 25 actions per plan) and ignores `action_id`; EmbodiedBench's evaluator
  executes `action_id`.
- The 30-action and 10-invalid-action limits are EBAlfEnv's own and count the replayed prefix of the start state.
- A training episode also ends when a plan runs out without a rejected action, or when a turn does not parse; in both
  cases EmbodiedBench's evaluator asks for a new plan instead.
- `reward/<key>/mean` (success, violations, ...) are means over turn rows, so a trajectory counts once per turn.

## Rollout and trainer log-probs can disagree

A mismatch between the training and inference engines has been reported to cause problems in RL: rollouts are sampled
by vLLM, while PPO's log-probs are recomputed by the FSDP actor, and the two forwards of the same weights can disagree.
We monitor it with `training/rollout_actor_probs_pearson_corr`, logged every step, which reads about 0.997 in a healthy
run. Low from step 1 means a setup problem (usually transformers older than 5.19 or a missing patch); if it drops
later, stop the run and start it again with the same command and `OUT`, which resumes from the latest checkpoint.
JSON-grammar decoding in rollouts (`GUIDED_JSON=1`) can make the mismatch worse: use it with discretion. Pull requests
that make rollout inference consistent with the trainer are welcome.

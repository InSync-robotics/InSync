# InSync on EmbodiedBench

EB-ALFRED: SFT, then RL with InSync or GRPO, of Qwen3.5-4B and Gemma-4-E4B-it planners, and their evaluation (task
success and planning inconsistency). EB-Habitat: evaluation of the EB-ALFRED planners, without Habitat training.
This file covers setup and evaluation; [TRAINING.md](TRAINING.md) covers data, training and its details.

| Path | What |
|---|---|
| `insync_eb/verifier.py` | world-state verifier (hand-full, hand-empty, open opened, close closed, repeated error; the last three are `already-open`, `already-closed` and `futile-repeat` in the code) |
| `insync_eb/pool.py` | THOR environment pool: multi-turn sessions, reward `R = S - λV` (task success minus λ times the verified inconsistencies) with success floor 0.2 |
| `insync_eb/` (others) | verl rollouts (`agent_loop.py`, `reward.py`), data (`prepare_alfred`, `replay`, `traces`, `buffer`, `rl_dataset`), `sft.py`, `merge_fsdp_ckpt.py`, scoring (`score.py`, `habitat_*.py`) |
| `scripts/`, `patches/`, `configs/` | RL and evaluation scripts; verl, vLLM and EmbodiedBench patches with `apply.sh`; per-model RL settings, agent loops, X server example, generated `plan_schema.json` |
| `TRAINING.md` | how training works (diagram), data, training commands and settings, Gemma specifics, credit over turns |

## Setup

Run every command from this directory with `export PYTHONPATH=.`, and in `embench` also `export EB_ROOT=<checkout>`, a
checkout of [EmbodiedBench](https://github.com/EmbodiedBench/EmbodiedBench) (the planner prompt is EmbodiedBench's).

```bash
# embench (Python 3.9): EmbodiedBench (EB-ALFRED; EB-Habitat for the Habitat evaluation), installed per its README
git -C $EB_ROOT checkout 9be4e980e9cd6bcb38373cd4aab7c32724bdd401
patches/apply.sh --eb $EB_ROOT        # patches five EmbodiedBench files, writes configs/plan_schema.json; --check verifies
pip install flask                     # for the environment pool
# train (Python 3.11): RL; apply.sh accepts verl 0.9.1 (or 0.9.0) and vLLM 0.28.0 only
uv pip install -r requirements/train.txt --override <(echo transformers==5.19.0)
patches/apply.sh --venv <train venv>  # re-run after any reinstall of verl or vLLM; --check verifies
# serve (Python 3.11): SFT and the evaluation vLLM servers
pip install -r requirements/serve.txt
```

The EmbodiedBench patch (no context lines: it applies only to an unmodified checkout at that commit) adds metadata
snapshots and a probe log, deterministic physics, one X-screen tile per THOR window, ALFRED-train splits, bounded
evaluator retries, `RoboAgent-*` routing to a local vLLM server with thinking off, and Habitat episode sharding.
`configs/plan_schema.json` is EmbodiedBench's plan schema, which RL with the JSON grammar needs. Training refuses an
unpatched `train`, evaluation an unpatched EmbodiedBench. Keep `train` apart from the RoboLab trainer's environment.

THOR renders through a headless X server with one screen per GPU (`configs/xorg.conf.example`; displays `:1.0`,
`:1.1`, ...). Each THOR window takes a 520×520 tile: 45 fit on a 4096×4096 screen, 13 on a 2560×1600 screen with
`export EB_X_PITCH=512`.

## Evaluation

EB-ALFRED: 300 episodes, no in-context examples, greedy JSON-schema decoding, thinking off, deterministic physics, at
most 30 executed actions.

```bash
MODEL_DIR=qwen_insync_s130 OUT=eval/insync_s130 EB_ROOT=$EB_ROOT PYBIN=<embench>/bin/python \
VLLM=<serve>/bin/vllm VLLM_GPUS=0,1 X_DISPLAYS=1.0 bash scripts/eval_alfred.sh
```

`MODEL_DIR` is a merged model: your own, or a download of
[`ebalfred-qwen35-insync`](https://huggingface.co/insync-robotics/ebalfred-qwen35-insync) (step 130) or
[`ebalfred-gemma4-e4b-insync`](https://huggingface.co/insync-robotics/ebalfred-gemma4-e4b-insync) (step 300), which
needs only `embench`, `serve` and the X server. `OUT` is a new directory. The 36 shards take a tile each on
`X_DISPLAYS`: one 4096×4096 screen holds them, 2560×1600 screens need three (`X_DISPLAYS=1.0,1.1,1.2` with
`EB_X_PITCH=512`). `$OUT/summary.json` holds `SR` and `viol_per_100_actions` (the inconsistency of the results table)
with episode-bootstrap 95% CIs; an episode abandoned after three simulator errors counts as a failure, and the script
prints how many there were.

EB-Habitat (EmbodiedBench's 10-shot prompt; add `SHARE=0.45` for Gemma):

```bash
MODEL_DIR=qwen_insync_s130 TAG=insync_s130 EB_ROOT=$EB_ROOT PYBIN=<embench with habitat>/bin/python \
VLLM=<serve>/bin/vllm VLLM_GPUS=0 SIM_GPUS=0 bash scripts/eval_habitat.sh
```

It writes `$EB_ROOT/running/eb_habitat/RoboAgent-insync-<TAG>_hab_<TAG>/summary.json` (`SR`,
`verifier.viol_per_100_actions`), prints both, and keeps its logs in the temporary directory it names.

## Results

EB-ALFRED (paper, Table 1) and EB-Habitat, 300 episodes each:

| Model | Method | EB-ALFRED SR | EB-ALFRED viol./100 actions | EB-Habitat SR | EB-Habitat viol./100 actions |
|---|---|---|---|---|---|
| Qwen3.5-4B | SFT | 63.3 | 12.57 | 32.3 | 6.48 |
| | GRPO | 72.7 | 7.65 | 43.3 | 2.16 |
| | InSync | 83.7 | 2.18 | 56.3 | 0.69 |
| Gemma-4-E4B-it | SFT | 55.7 | 16.86 | 38.3 | 1.59 |
| | GRPO | 74.3 | 14.24 | 39.3 | 1.79 |
| | InSync | 80.7 | 2.83 | 53.7 | 0.29 |

Both inconsistency columns are `viol_per_100_actions` in `summary.json`: verified inconsistencies per 100 executed
actions, where an action matching two rules counts twice (`pct_actions`, also written, counts it once).

## Configuration

The evaluation scripts read these environment variables.

| Script | Setting | Default | Meaning |
|---|---|---|---|
| `scripts/eval_*.sh` | `VLLM_GPUS` | 0 | GPUs to serve the model on, one vLLM server each |
| | `SIM_GPUS` | same as `VLLM_GPUS` | GPUs for Habitat rendering |
| | `X_DISPLAYS` | `1.0` | X screens for AI2-THOR |
| | `PORT` | 8420 (ALFRED), 8440 (Habitat) | port of the first vLLM server |
| | `SHARE` | 0.45 (ALFRED), 0.30 (Habitat) | fraction of GPU memory per vLLM server |

## Troubleshooting

- The evaluation scripts serve the model as `RoboAgent-insync-<name>` (`<name>` is the last part of `OUT`, or `TAG`)
  and refuse a name containing `qwen`, `gpt`, `gemini`, `claude` or `InternVL`: EmbodiedBench picks its request format
  from the model name.
- Two processes on one X screen corrupt each other's frames: the pool, a second pool and each evaluation need their own
  screens.

## Tests

`PYTHONPATH=. pytest tests` (any env with pytest; `tests/test_advantage.py` and `tests/test_agent_loop.py` run in the
patched train env, `tests/test_sft_data.py` needs torch and Pillow, and each is skipped where its imports are missing).

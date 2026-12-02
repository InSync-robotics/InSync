# InSync on RoboLab-120

A Qwen3.5-4B planner (System 2) writes one instruction per decision for a frozen executor (System 1: π0.5
`pi05_droid_jointpos` or Cosmos3-Nano-Policy-DROID) in RoboLab (Isaac Lab, DROID Franka). It sees the goal, up to five
past exterior frames (320 px wide) and the current exterior and wrist frames (1280×720), and answers
`{observation, progress, reasoning, instruction}`. The executor runs each instruction for 10 π0.5 calls × 15 steps
(150 control steps) or 5 Cosmos3 calls × 32 (160). The planner is trained with verl GRPO; the reward is computed in the
environment pools from simulator ground truth, with the world-state judge `../common/judge_v5.py` checking every
instruction against what the executor actually did.

This file covers setup and evaluation; [TRAINING.md](TRAINING.md) covers training. Run the commands from `robolab/`.

## Files

| Path | What |
|---|---|
| `scripts/launch_pools.sh` | environment pools of a training run: `insync_robolab/pool.py` (Isaac Sim, 8 lockstep envs, judge + `reward.py`) per GPU, and the batched π0.5 servers (`insync_robolab/pi05_batch_server.py`) |
| `scripts/train.sh` | verl trainer: `insync_robolab/agent_loop.py` (`configs/agent_loops.yaml`), data from `insync_robolab/build_dataset.py` on `configs/tasks_train23.txt` |
| `scripts/merge_ckpt.sh` | FSDP checkpoint → HF model |
| `scripts/eval.sh` | RoboLab-120 evaluation (`configs/tasks_all120.txt`, `insync_robolab/fast_env.py`, `insync_robolab/volo_cosmos3_view.py`), then `insync_robolab/score_v5.py` (judges every decision) and `insync_robolab/summarize.py` (SR, Score, inconsistency) |
| `scripts/serve_{pi05,cosmos3,planner}.sh` | executor and planner servers |
| `patches/` | verl, vLLM, RoboLab and VoLoAgent patches; `patches/apply.sh` applies and checks them |
| `configs/example.env` | machine settings every script reads |
| `TRAINING.md` | how training works (diagram) and how to run it |
| `../common/` | planner prompt and parser (`prompts.py`) and world-state judge (`judge_v5.py`), shared with `../libero/` |

## Setup

| Component | Version | Notes |
|---|---|---|
| RoboLab | `NVlabs/RoboLab` tag `v0.3.0` (+ git-LFS assets) | `uv sync --extra isaac50` (Isaac Sim 5.0, Isaac Lab 2.2, Python 3.11); add `flask` and `openpi-client` (`openpi/packages/openpi-client`) to its venv |
| π0.5 | `xuningy/openpi` @ `aa64205`, config `pi05_droid_jointpos` | checkpoint `gs://openpi-assets-simeval/pi05_droid_jointpos` (public) |
| VoLoAgent (eval proxy) | `NVlabs/VoLoAgent` @ `b4e6230` | provides `vlm-orchestrator` |
| planner serving | vLLM 0.25.1 | `Qwen/Qwen3.5-4B` |
| trainer | verl 0.9.0, vLLM 0.28.0, torch 2.13.0, transformers 5.10.4, ray 2.58.0, transferqueue 0.1.10, bitsandbytes 0.50.2, qwen-vl-utils 0.0.14 | CUDA 13 driver |
| Cosmos3 (optional) | `NVIDIA/cosmos-framework` @ `cf5d68c` | `UV_LINK_MODE=copy uv sync --all-extras --group=cu130-torch213-train --group=policy-server`; checkpoint `nvidia/Cosmos3-Nano-Policy-DROID` (~30 GB + Wan2.2 VAE, fetched at first start) |

```bash
# each target is optional: an evaluation needs --robolab and --volo, training needs --verl-python
bash patches/apply.sh --verl-python /path/to/verl_env/bin/python --robolab /path/to/RoboLab --volo /path/to/VoLoAgent
bash patches/apply.sh --check ...       # same arguments: every line "applied", exit 0; a verl/vLLM reinstall reverts them
cp configs/example.env my.env && $EDITOR my.env && source my.env
```

| Patch | What it changes |
|---|---|
| `verl/advantage_turn_weight` | splits a trajectory's advantage over its turns (×K̄ overall); `INSYNC_CREDIT` picks the split (TRAINING.md) |
| `verl/turn_credit_fields` | the trainer reads the per-decision fields of `INSYNC_CREDIT=turn` and logs `insync/*` |
| `verl/one_update_per_step` | one optimizer step per training step, whatever the number of turns; logs `reward/*` |
| `verl/memory_reserve`, `vllm/flashinfer_import_guard` | trainer memory; vLLM import |
| `robolab/raw_contacts` | raw gripper contacts and end-effector position in the evaluation logs (the judge needs them) |
| `volo/next_goal_view` | the planner's evaluation view as in training: wrist frame and 320-px history |

The trainer venv is its own: `apply.sh` refuses any verl other than 0.9.0 or vLLM other than 0.28.0, and a venv patched
by `../embodiedbench/` (the two patch sets change the same files). Isaac Sim needs RTX cards: a pool (8 envs) takes
about 13 GB, a π0.5 server about 10 GB. A Cosmos3 server takes about 33 GB and answers one request at a time
(~2.3 s per call on an A100).

## Evaluation

RoboLab-120, 3 episodes per task (360), fixed layouts, vague goals, greedy planner:

```bash
hf download insync-robotics/robolab-qwen35-insync-planner-pi05 --local-dir $WORK_DIR/hf/insync_pi05
RUN=insync_pi05_vague PLANNER=$WORK_DIR/hf/insync_pi05 PLANNER_GPU=0 GPUS="1 2 3 4 5" bash scripts/eval.sh
RUN=pi05_vague PLANNER=none GPUS="0 1 2" bash scripts/eval.sh                       # executor alone
bash scripts/serve_cosmos3.sh 6 28001 & bash scripts/serve_cosmos3.sh 7 28002 &     # cross-policy: Cosmos3 executor
RUN=insync_pi05_on_cosmos3 EXECUTOR=cosmos3 COSMOS3_SERVERS=127.0.0.1:28001,127.0.0.1:28002 \
  PLANNER=$WORK_DIR/hf/insync_pi05 PLANNER_GPU=0 GPUS="1 2" bash scripts/eval.sh
```

`PLANNER` is a planner directory: a released planner
([`robolab-qwen35-insync-planner-pi05`](https://huggingface.co/insync-robotics/robolab-qwen35-insync-planner-pi05),
trained over π0.5;
[`robolab-qwen35-insync-planner-cosmos3`](https://huggingface.co/insync-robotics/robolab-qwen35-insync-planner-cosmos3),
trained over Cosmos3), a checkpoint merged with `merge_ckpt.sh`, `$QWEN_DIR` for the zero-shot rows, or `none`. The
native Cosmos3 reasoner row passes the reasoner tower of Cosmos3-Nano exported as an HF model
(`cosmos_framework.scripts.convert_model_to_vlm_safetensors`). `INSTRUCTION_TYPE=default` gives the full instructions. With
`EXECUTOR=cosmos3` the planner sees the raw 1280×720 shoulder and wrist views, as in training
(`insync_robolab/volo_cosmos3_view.py`).
`configs/tasks_val24.txt` is the validation set used for checkpoint selection: the 23 training tasks plus
UnstackRubiksCubeTask, 3 episodes each, default instructions (`TASKS=configs/tasks_val24.txt INSTRUCTION_TYPE=default`).

Output in `$WORK_DIR/eval/<RUN>/`: `metrics.json` (success rate, RoboLab Score, inconsistency = % of planner decisions
with at least one of the six judge families; overall and split into the 23 training / 97 held-out tasks),
`decisions_v5.jsonl` (every judged decision), RoboLab's records in `robolab_s*/`, logs in `logs/`. Before it starts
anything, `eval.sh` stops (exit 2) on a missing setting, an existing `$WORK_DIR/eval/<RUN>`, an unpatched RoboLab or a
port that already answers (a second evaluation on the node needs its own `BASE_PORT`). It exits 1 when the planner
server exits before it answers, when a stack never ran (`exit no_...` in its log) or when `metrics.json` counts fewer
than `NUM_RUNS` (3) × tasks episodes (a stalled or crashed client).

## Results

Vague instructions, 360 episodes; appendix table "Full RoboLab-120 results" (SR / Score / inconsistency, %):

| Planner | Executor | SR | Score | Inc. |
|---|---|---|---|---|
| none | π0.5 | 17.8 | 29.3 | – |
| Qwen3.5-4B zero-shot | π0.5 | 13.9 | 28.2 | 7.9 |
| InSync (π0.5-trained) | π0.5 | 30.3 | 43.4 | 2.9 |
| none (published) | Cosmos3 | 20.6 | 33.2 | – |
| native Cosmos3 reasoner | Cosmos3 | 28.6 | 45.4 | – |
| Qwen3.5-4B zero-shot | Cosmos3 | 18.6 | 35.2 | 14.7 |
| InSync (Cosmos3-trained) | Cosmos3 | 40.8 | 53.1 | 3.4 |
| InSync (π0.5-trained) | Cosmos3 | 35.8 | 50.2 | 4.3 |

Training (23) / held-out (97) tasks with π0.5 (appendix table "Training vs. held-out"): InSync 43.5 / 27.1 SR. The
Cosmos3-trained InSync planner reaches 27.5 % SR (2.2 % Inc.) with π0.5 (appendix "Transfer from Cosmos3 to π0.5").

## Logs

- Evaluation: `$WORK_DIR/eval/<RUN>/logs/` (planner, servers, proxies, one client per stack, `score_v5.log`).

## Tests

```bash
pytest tests      # CPU only. test_advantage.py needs the patched trainer venv (else skipped); test_launch_pools_stop.py
                  # starts and stops shell loops of its own (bash and ps)
```

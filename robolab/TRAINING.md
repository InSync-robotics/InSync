# Training on RoboLab-120

Training of the RoboLab planner: GRPO from Qwen3.5-4B, then InSync from the GRPO model. Setup is in [README.md](README.md#setup);
run the commands from `robolab/`.

## How training works

```mermaid
flowchart LR
  subgraph T["trainer node: scripts/train.sh (verl)"]
    direction TB
    A["FSDP actor<br/>Qwen3.5-4B planner"] -->|weights| V["vLLM<br/>rollouts"]
    V --> L["agent loop<br/>insync_robolab/agent_loop.py"]
    L -->|"decisions + rewards"| ADV["advantage over turns<br/>(INSYNC_CREDIT)"]
    ADV -->|"one optimizer step"| A
  end
  subgraph P["each RTX node: scripts/launch_pools.sh"]
    direction TB
    PO["pool.py, one per GPU<br/>Isaac Sim, 8 lockstep envs"]
    E["executor server<br/>π0.5 or Cosmos3"]
    J["judge_v5 + reward.py"]
    PO -->|"instruction + frames"| E
    E -->|actions| PO
    PO --> J
  end
  L -->|"/reset, /step: planner JSON"| PO
  PO -->|"next prompt: goal + frames"| L
  PO -->|"/close: reward, per-turn penalty"| L
```

One training step:

1. Each prompt (a task and a goal) is a group of 8 rollouts, run by one pool's 8 lockstep envs from the same jittered
   layout. verl keeps sampling groups until it has `TRAIN_BS` whose rewards are not all equal (DAPO filtering).
2. At each decision the planner, served by vLLM inside the trainer, answers with its JSON; the agent loop sends it to
   the pool (`/step`), which parses the instruction, has the frozen executor run it, and returns the next prompt (the
   goal, up to five past frames, the current exterior and wrist frames).
3. When the episode ends, `/close` judges every decision against the simulator state taken before it (`judge_v5`)
   and returns the reward R and each decision's share of the penalty (`reward.py`).
4. The trainer splits each rollout's advantage over its decisions (`INSYNC_CREDIT`) and takes one optimizer step, then
   syncs the weights to vLLM. Rollouts are asynchronous: the next batch is generated while this one trains, so a
   rollout is at most one policy version behind.

λ lives in the pools (`ARM`), so GRPO and InSync differ only in the reward the pools return.

## Commands

**1. GRPO** (λ = 0, from Qwen3.5-4B). Start the environment pools on every RTX node (here π0.5 runs on 24 GB cards of
its own); `launch_pools.sh` prints `LL_POOL_URLS=...` for the trainer.

```bash
PI05_MEM_FRACTION=0.60 RUN=grpo ARM=grpo SIM_GPUS="0 1 2 3" PI05_GPUS="4 4 5 5" bash scripts/launch_pools.sh
RUN=grpo ARM=grpo LL_POOL_URLS=http://127.0.0.1:18900,... bash scripts/train.sh
bash scripts/merge_ckpt.sh grpo 40 $WORK_DIR/hf/grpo_s40
```

**2. InSync** (λ = 0.25, from the GRPO step-40 model, which is also the KL reference). λ is set on the pools, so restart
them on every node with `ARM=insync`:

```bash
RUN=grpo bash scripts/launch_pools.sh --stop
PI05_MEM_FRACTION=0.60 RUN=insync ARM=insync SIM_GPUS="0 1 2 3" PI05_GPUS="4 4 5 5" bash scripts/launch_pools.sh
RUN=insync ARM=insync INIT=$WORK_DIR/hf/grpo_s40 GPUS=0,1,2 TRAIN_BS=33 ROLLOUT_TP=1 VLLM_MEM_UTIL=0.22 \
  LL_POOL_URLS=http://127.0.0.1:18900,... bash scripts/train.sh
bash scripts/merge_ckpt.sh insync 20 $WORK_DIR/hf/insync_s20
```

**Over Cosmos3.** Start the Cosmos3 servers before the pools (the launcher stops if one is not listening), and give
the pools `EXECUTOR=cosmos3 COSMOS3_SERVERS=...` instead of `PI05_GPUS`. The rest is as above:

```bash
bash scripts/serve_cosmos3.sh <gpu> 28001 &      # one per GPU, about 33 GB each
EXECUTOR=cosmos3 COSMOS3_SERVERS=127.0.0.1:28001,... RUN=c3_grpo ARM=grpo SIM_GPUS="0 1 2 3" bash scripts/launch_pools.sh
RUN=c3_grpo ARM=grpo GPUS=0,1,2 TRAIN_BS=33 ROLLOUT_TP=1 VLLM_MEM_UTIL=0.10 LL_POOL_URLS=... bash scripts/train.sh
bash scripts/merge_ckpt.sh c3_grpo 40 $WORK_DIR/hf/c3_grpo_s40
RUN=c3_grpo bash scripts/launch_pools.sh --stop
EXECUTOR=cosmos3 COSMOS3_SERVERS=127.0.0.1:28001,... RUN=c3_insync ARM=insync SIM_GPUS="0 1 2 3" bash scripts/launch_pools.sh
RUN=c3_insync ARM=insync INIT=$WORK_DIR/hf/c3_grpo_s40 GPUS=0,1,2 TRAIN_BS=33 ROLLOUT_TP=1 \
  VLLM_MEM_UTIL=0.10 LL_POOL_URLS=... bash scripts/train.sh
bash scripts/merge_ckpt.sh c3_insync 20 $WORK_DIR/hf/c3_insync_s20
```

The number of trainer GPUs only follows the machines at hand: 4 GPUs with 32 prompts per step (the defaults) or 3 with
33, since verl needs `TRAIN_BS` × 8 divisible by the GPU count. `VLLM_MEM_UTIL` is a fraction of the card. The trainer
claims the free memory of its cards at start-up, except `INSYNC_LEAVE_FREE_INIT_GB` (20 GB): a Cosmos3 server sharing
a trainer card must start first, and on 80 GB cards the servers need cards of their own.

`train.sh` first checks the trainer venv's patches (`patches/apply.sh --check`), then prints `pools ok: {...}` after
checking that every pool is listed once and runs this arm's λ, the task list and groups of 8.

Both methods: the 23 training tasks with ±5 cm object jitter and a vague or default goal per group; 8 rollouts per
prompt (one group = one pool's 8 lockstep envs, same layout and goal); lr 1e-6 (5 warm-up steps), KL 0.03, entropy 0.003,
temperature 1.0, DAPO group filtering on the final reward, asynchronous colocated rollouts (≤ 2 policy versions,
token-level truncated IS 2.0). A rollout ends at success, at the task's time budget, after 40 decisions, or after 3
consecutive decisions (the first not counted) that change neither the subtask score nor a target object's 5 cm
displacement band.

Reward (`insync_robolab/reward.py`): success → max(1 − P, 0.6); failure with progress → clip(0.5·score − P, 0.05, 0.499);
otherwise −P, where P = λ·Σ_t min(h_t, 1) + 0.25·(unparseable decisions) and h_t counts the judge's flags at decision t
(table below). An unparseable answer runs the previous instruction (the goal at the first decision) and costs 0.25 in
every arm. Credit over turns: `INSYNC_CREDIT=turn` (default) charges the penalty to the turns the judge flagged,
`episode` splits a rollout's advantage evenly over its turns.

| Judge family (`common/judge_v5.py`) | Error type in the paper's rule table |
|---|---|
| `phantom_hold` | Place with empty gripper |
| `missed_drop` | Place after object was dropped |
| `wrong_held` | Wrong object in gripper |
| `hand_full` | Pick up with full gripper |
| `already_done` | Move object already in place |
| `false_completion` | Stop before task is done |

A pool reset, step or close that fails makes the agent loop drop the whole group, and verl refills it, so an episode the
pool could not run or score never enters a batch. A run ends at step `TARGET` (default 40 for GRPO, 20 for InSync).
Checkpoints are written every 2 steps; `ckpts_keep/` keeps every 10th step and step `TARGET`, so any other step needs
`TARGET=<step>` from the run's first launch. A relaunch of the same `RUN` resumes from its latest checkpoint and stops
unless `ARM`, the pools' executor, `INSYNC_CREDIT`, `INIT`, `TRAIN_BS` and `TASKS` equal those the checkpoint was
trained with (`$WORK_DIR/runs/<RUN>/run_settings`).
`build_dataset.py` writes `train.parquet` (the 23 tasks × 112 rows) and a 4-row `val.parquet` that verl requires and
never evaluates here.

## Pools on another node

The pools and executor servers have no authentication and listen on 127.0.0.1. With the trainer on another node,
forward each pool port (`ssh -N -L 18900:127.0.0.1:18900 -L 18901:127.0.0.1:18901 ... <pool node>`) and give the
trainer `LL_POOL_URLS=http://127.0.0.1:18900,...`, or start the pools with `POOL_BIND=<private address>`; never bind a
public interface. With several pool nodes tunnelled to one trainer, give each node its own `PORT` (e.g. `PORT=19000`
on the second) so that the tunnels and `LL_POOL_URLS` do not collide. A Cosmos3 server on another machine is reached
the same way: `ssh -N -R 28001:127.0.0.1:28001 <pool node>` from the server's machine, then
`COSMOS3_SERVERS=127.0.0.1:28001,...` on the pool node. On a shared trainer machine also keep the trainer's own
services off public interfaces: `RAY_AUTH_MODE=token`, `NCCL_SOCKET_IFNAME=lo`, `GLOO_SOCKET_IFNAME=lo`,
`VLLM_HOST_IP=127.0.0.1`. The π0.5 server that `eval.sh` starts is openpi's own `serve_policy.py`, which listens on all
interfaces (ports `BASE_PORT`+20+k): firewall them.

## Logs

- Pools: `$WORK_DIR/pools/<RUN>/<short hostname>/logs/`. Frames: `$WORK_DIR/frames/<RUN>_p<port>/` (kept 6 h).
  `$WORK_DIR/frames/outcomes_<RUN>_p<port>.jsonl`: one line per finished training rollout (task, goal, reward, success,
  and per decision the planner's text, instruction and judge families).
- Trainer: `$WORK_DIR/runs/<RUN>/run.log`, `metrics.jsonl` (`reward/*`; `insync/per_turn_credit` is 1 under
  `INSYNC_CREDIT=turn`), `keeper.log`, `run_settings`. Checkpoints: `$WORK_DIR/ckpt/<RUN>/ckpts{,_keep}/`.

## Troubleshooting

- A checkpoint holds verl's TransferQueue snapshot, more than 100 GB of rollout images beside the 28 GB actor: watch
  free space on `$WORK_DIR/ckpt`.
- An executor server that stays down stalls training on refills: look for `robolab ... failed` in `run.log` and for
  errors in the pool logs.
- The trainer reads `LL_POOL_URLS` once: adding pools means restarting it (a tunnel that comes back on the same port is
  picked up).
- `RUN=<run> bash scripts/launch_pools.sh --stop` acts only on the node it runs on, and only on that `RUN`; a launch
  refuses ports that still answer.

# LIBERO-PRO zero-shot evaluation

Planners trained on RoboLab, used on LIBERO-PRO without further training, with the frozen openpi `pi05_libero` policy as
System 1. One result row is 800 episodes: 8 suites (the position `*_swap` and task `*_task` perturbations of
LIBERO-Spatial, -Object, -Goal and -10) × 10 tasks × 10 initial states.

| Path | What |
|---|---|
| `serve_pi05.sh` | π0.5-LIBERO websocket server (openpi) |
| `serve_planner.sh` | planner server (vLLM, OpenAI API) |
| `libero_eval.py` | episodes with planner + π0.5, or π0.5 alone; writes `episodes.jsonl`, `decisions.jsonl` (with simulator ground truth) |
| `judge_libero.py` | the world-state judge (`common/judge_v5.py`) with the LIBERO object lexicon and two LIBERO rules |
| `summarize.py` | SR and inconsistency rate per perturbation |
| `tests/` | judge checks on hand-built snapshots; `libero_eval.py` and `summarize.py` with a stub simulator and stub servers |

## Setup

Three environments: the simulator (Python 3.8), openpi (the π0.5 server) and vLLM (the planner server).

**openpi** ([Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)): tested with the checkout
`../robolab/README.md` uses, `xuningy/openpi` @ `aa64205`, cloned to `$OPENPI_DIR`. Its
`scripts/serve_policy.py --env LIBERO` serves config `pi05_libero` with the checkpoint
`gs://openpi-assets/checkpoints/pi05_libero` (downloaded on first start; cache: `OPENPI_DATA_HOME`, default `~/.cache/openpi`).

```bash
git clone https://github.com/xuningy/openpi $OPENPI_DIR && git -C $OPENPI_DIR checkout aa64205
(cd $OPENPI_DIR && GIT_LFS_SKIP_SMUDGE=1 uv sync)
```

**LIBERO-PRO** ([Zxy-MLlab/LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), commit `eafdb80`) with the bddl and
init files of the perturbed suites from the [LIBERO-Pro dataset](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)
(revision `c86fc3b`). Run this from the repository root: it creates `LIBERO-PRO/`, `libero_data/`, `libero_venv/` and
`libero_config/` there (all git-ignored).

```bash
git clone https://github.com/Zxy-MLlab/LIBERO-PRO && git -C LIBERO-PRO checkout eafdb80
hf download zhouxueyang/LIBERO-Pro --repo-type dataset --local-dir libero_data \
    --revision c86fc3b8293185a6f373677018ff3e37f8391602
cp -r libero_data/bddl_files/. LIBERO-PRO/libero/libero/bddl_files/
cp -r libero_data/init_files/. LIBERO-PRO/libero/libero/init_files/     # four directories exist already; the files are the same

uv venv --python 3.8 libero_venv
uv pip install --python libero_venv/bin/python -r $OPENPI_DIR/examples/libero/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy unsafe-best-match   # robosuite 1.4.1, mujoco 3.2.3
uv pip install --python libero_venv/bin/python bddl==1.0.1 easydict==1.9 gym==0.25.2 cloudpickle==2.1.0 \
    future==0.18.2 einops==0.4.1 hydra-core==1.2.0 requests pytest $OPENPI_DIR/packages/openpi-client
uv pip install --python libero_venv/bin/python -e LIBERO-PRO

mkdir -p libero_config && cat > libero_config/config.yaml <<EOF
benchmark_root: $PWD/LIBERO-PRO/libero/libero
bddl_files: $PWD/LIBERO-PRO/libero/libero/bddl_files
init_states: $PWD/LIBERO-PRO/libero/libero/init_files
datasets: $PWD/LIBERO-PRO/libero/datasets
assets: $PWD/LIBERO-PRO/libero/libero/assets
EOF
```

**vLLM** in its own environment (tested with vLLM 0.25.1, transformers 5.14.1). `serve_planner.sh` runs `$VLLM`, default
`vllm` on `PATH`.

## Evaluation

From the repository root, in this order. The two servers run until stopped: start each in its own shell.

```bash
export PYTHONPATH=$PWD/LIBERO-PRO LIBERO_CONFIG_PATH=$PWD/libero_config MUJOCO_GL=egl   # `libero` has no top-level __init__.py
OPENPI_DIR=<openpi checkout> bash libero/serve_pi05.sh 0 8000         # <gpu> [port]: the π0.5 server
bash libero/serve_planner.sh 1 8100 <planner model> planner           # <gpu> <port> <model dir or HF id> <served name>
# wait until `curl -s 127.0.0.1:8100/v1/models` lists planner: libero_eval.py stops if the server is not up yet
libero_venv/bin/python libero/libero_eval.py --out runs/insync --port 8000 --egl-gpu 0 \
    --planner-url http://127.0.0.1:8100/v1                            # runs/insync/{episodes,decisions}.jsonl, args.json
libero_venv/bin/python libero/libero_eval.py --out runs/pi05 --port 8000 --egl-gpu 0    # π0.5 alone, on the BDDL goal
python3 libero/summarize.py pi05=runs/pi05 insync=runs/insync         # prints the table of Results
```

The served name `planner` is the default `--planner-model` of `libero_eval.py`. Use a new `--out` for every planner.

Planner models (`serve_planner.sh` takes a model directory or a Hugging Face id): `Qwen/Qwen3.5-4B` for the zero-shot
row, and the released InSync planner trained on RoboLab over π0.5,
[`insync-robotics/robolab-qwen35-insync-planner-pi05`](https://huggingface.co/insync-robotics/robolab-qwen35-insync-planner-pi05),
for the InSync row.

| Option | Meaning |
|---|---|
| `--port 8000,8001` | spread the sim workers over several π0.5 servers (same `--host`) |
| `--workers N` | sim processes (default 8) |
| `--egl-gpu N` | GPU for MuJoCo rendering |
| `--max-history N` | earlier frames sent to the planner (default 5). A request carries N + 2 images (with the current and the wrist frame) and `serve_planner.sh` accepts 8 (`--limit-mm-per-prompt.image 8`): raise that limit for N > 6 |
| `--decision-frames 1` | save the planner's input frames at every decision (`<out>/frames/`) |
| `--tasks 0 --trials 1` | a smoke run; the protocol is every task with `--init-offset 1 --trials 10` |
| `summarize.py --by-suite`, `--write` | one column pair per suite; the per-decision verdicts in `<run>/judged.jsonl` |

## Protocol

The defaults are the paper's protocol:

| Setting | Default |
|---|---|
| Suites | `libero_{spatial,object,goal,10}_{swap,task}`, all 10 tasks each |
| Initial states | stored states 1..10 (`--init-offset 1 --trials 10`) |
| Goal text | the BDDL `(:language ...)` sentence (`benchmark.Task.language` comes from the file name and is the unperturbed sentence for `*_task`) |
| π0.5 | 224 px third-person + wrist images, 5 of 10 predicted actions executed per call, 10 settle steps, step limit 220 / 280 / 300 / 520 (spatial / object / goal / 10), seed 7 |
| Planner cadence | one decision before the first action, then every 10 π0.5 calls (50 control steps) |
| Planner input | goal, ≤ 5 earlier third-person frames, current third-person + wrist frame (256 px, JPEG q90), prompt `common/prompts.py`, temperature 0, thinking off |

## Troubleshooting

- A planner that cannot be reached is an error, never a π0.5-alone episode: `libero_eval.py` stops before the first
  episode when `--planner-url` does not answer or does not list `--planner-model` under `/models`, and an episode
  whose planner call fails three times is recorded with `"error"`.
- The exit status is 0 only when every episode ran without an error. Running the same command again runs the missing
  and failed episodes and skips the finished ones; a rerun stops before the first episode when the planner (the model
  path its server loaded) or a protocol setting differs from the run recorded in `<out>/args.json`.
- Only an answer that cannot be parsed keeps the previous instruction (the goal at the first decision), as in the RoboLab evaluation;
  `summarize.py` prints how many decisions did.
- Under the table `summarize.py` prints `<name>: <n> episodes, <m> decisions; <flag counts>`. The protocol gives 800
  episodes per row.

## Results

SR: successful episodes / episodes. Inc.: planner decisions whose instruction to π0.5 has at least one of the six error
types (`phantom_hold`, `missed_drop`, `wrong_held`, `hand_full`, `already_done`, `false_completion`) / planner decisions.
Each decision is judged against the simulator state at that decision, the previous decision and the next state.

Paper results (SR / Inc., %):

| Method | Position | Task | Overall |
|---|---|---|---|
| π0.5 | 26.0 / – | 24.8 / – | 25.4 / – |
| Qwen3.5-4B zero-shot + π0.5 | 30.0 / 16.5 | 20.3 / 20.7 | 25.1 / 18.6 |
| InSync + π0.5 | 31.5 / 5.0 | 24.3 / 6.7 | 27.9 / 5.9 |

## Tests

```bash
libero_venv/bin/python -m pytest libero/tests
```

No simulator, GPU or server is needed. Run it separately from `robolab/tests`: importing `judge_libero` installs the
LIBERO lexicon and rules into `common.judge_v5` for the whole process.

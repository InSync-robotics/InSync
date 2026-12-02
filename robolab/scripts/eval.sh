#!/usr/bin/env bash
# RoboLab-120 evaluation on one node. One planner (vLLM) plus, on every GPU in GPUS, a stack of executor server (pi0.5;
# Cosmos3 servers are external) + VoLo next-goal proxy + a 1-env RoboLab client working through its share of the tasks
# (longest first onto the least-loaded stack). Then every decision is judged (score_v5.py) and the paper metrics are
# written to $WORK_DIR/eval/<RUN>/metrics.json (summarize.py).
#
#   RUN=insync_s20_vague PLANNER=$WORK_DIR/hf/insync_s20 PLANNER_GPU=0 GPUS="1 2 3" bash eval.sh
#   RUN=x EXECUTOR=cosmos3 COSMOS3_SERVERS=host:port,... PLANNER=... PLANNER_GPU=0 GPUS="1 2 3" bash eval.sh
#   RUN=pi05_alone PLANNER=none GPUS="0 1 2" bash eval.sh            (executor alone, given the task instruction)
#   RUN=x bash eval.sh --stop
# Options: INSTRUCTION_TYPE (vague | default; default vague), NUM_RUNS (3), TASKS (configs/tasks_all120.txt; a relative
# path is tried from the current directory, then from robolab/), BASE_PORT (8100; a second evaluation on the same node
# needs another one), STALL_S (900: a client whose log is silent this long is killed and its shard reported),
# SERVER_WAIT_S (3600: how long a stack waits for its executor server and proxy), VIDEO_MODE (RoboLab
# --video-mode, default sensor).
# Exits 2, before anything starts, on a missing or invalid setting, an existing $WORK_DIR/eval/<RUN>, an unpatched
# RoboLab or a port in use; exits 1 when the planner server exits before it answers, a stack never ran or fewer than
# NUM_RUNS x tasks episodes were recorded (a stalled or crashed client).
# The pi0.5 server started here is openpi's own serve_policy.py, which listens on ALL interfaces without authentication
# (ports BASE_PORT+20+k): firewall them. Everything else binds 127.0.0.1.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
[ -z "${INSYNC_ENV:-}" ] || source "$INSYNC_ENV"
need() { local v; for v; do [ -n "${!v:-}" ] || { echo "$v is not set (see the header of $0)"; exit 2; }; done; }
need RUN WORK_DIR
OUT=$WORK_DIR/eval/$RUN
if [ "${1:-}" = --stop ]; then
  while read -r pid what; do kill -- -"$pid" 2>/dev/null && echo "stopped $what"; done < "$OUT/pids"; exit 0
fi
need PLANNER GPUS ROBOLAB_DIR ROBOLAB_PY
EXECUTOR=${EXECUTOR:-pi05}; IT=${INSTRUCTION_TYPE:-vague}; NR=${NUM_RUNS:-3}; BP=${BASE_PORT:-8100}
TASKS=${TASKS:-$R/configs/tasks_all120.txt}; STALL_S=${STALL_S:-900}; WAIT_S=${SERVER_WAIT_S:-3600}
if [ ! -f "$TASKS" ] && [ -f "$R/$TASKS" ]; then TASKS=$R/$TASKS; fi
[ -f "$TASKS" ] || { echo "TASKS=$TASKS: no such file"; exit 2; }
[ ! -e "$OUT" ] || { echo "$OUT exists (RoboLab skips episodes already recorded there): pick a new RUN"; exit 2; }
read -ra SG <<< "${GPUS//,/ }"; K=${#SG[@]}
case "$EXECUTOR" in
  pi05) CHECK=80 PROTO=openpi ;;     # VoLo counts 8 steps per pi0.5 call: 80 = 10 calls = 150 sim steps
  cosmos3) CHECK=160 PROTO=cosmos3   # 5 calls x 32 steps
           need COSMOS3_SERVERS; read -ra CS <<< "${COSMOS3_SERVERS//,/ }" ;;
  *) echo "EXECUTOR must be pi05 or cosmos3"; exit 2 ;;
esac
# what the chosen mode needs, before anything is started (a server that cannot start would otherwise be waited for)
[ "$EXECUTOR" != pi05 ] || need OPENPI_DIR OPENPI_PY PI05_CKPT
[ "$PLANNER" = none ] || need VOLO_BIN VLLM_BIN PLANNER_GPU
# the judge needs RoboLab's raw gripper contacts (patches/robolab); without them phantom-hold flags silently abstain
[ "$PLANNER" = none ] || bash "$R/patches/apply.sh" --check --robolab "$ROBOLAB_DIR" > /dev/null ||
  { echo "RoboLab is not patched: bash $R/patches/apply.sh --robolab $ROBOLAB_DIR"; exit 2; }
# every port this run listens on must be free: a run would otherwise use another run's planner, pi0.5 server or proxy
PORTS=(); [ "$PLANNER" = none ] || PORTS+=($((BP + 10)) $(seq $((BP + 50)) $((BP + 49 + K))))
[ "$EXECUTOR" != pi05 ] || PORTS+=($(seq $((BP + 20)) $((BP + 19 + K))))
for p in "${PORTS[@]}"; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then echo "port $p is in use (another evaluation?): set BASE_PORT"; exit 2; fi
done
mkdir -p "$OUT/logs"; : > "$OUT/pids"
start() { local name=$1; shift; setsid nohup "$@" > "$OUT/logs/$name.log" 2>&1 < /dev/null & echo "$! $name" >> "$OUT/pids"; }

python3 - "$TASKS" "$K" "$OUT" <<'PY'
import sys
tasks = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
k, out = int(sys.argv[2]), sys.argv[3]
load, shards = [0.0] * k, [[] for _ in range(k)]
for t in sorted(tasks, key=lambda t: -float(t[4]) if len(t) > 4 else 0):
    i = load.index(min(load)); shards[i].append(t); load[i] += float(t[4]) if len(t) > 4 else 60
for i, s in enumerate(shards):
    open(f"{out}/tasks_s{i}.txt", "w").write("".join("\t".join(t) + "\n" for t in s))
PY

URL=http://127.0.0.1:$((BP + 10))/v1; NAME=planner
if [ "$PLANNER" != none ]; then
  start planner bash "$R/scripts/serve_planner.sh" "$PLANNER_GPU" $((BP + 10)) "$PLANNER" "$NAME"; PP=$!
  until curl -s -m 5 "$URL/models" | grep -q "\"$NAME\""; do
    if ! kill -0 "$PP" 2>/dev/null; then
      echo "planner server exited; end of $OUT/logs/planner.log:"; tail -n 20 "$OUT/logs/planner.log"
      echo "nothing was evaluated: remove $OUT to use RUN=$RUN again"; exit 1
    fi
    sleep 10
  done
fi

for k in $(seq 0 $((K - 1))); do
  g=${SG[$k]}; SH=$OUT/shard_s$k; RO=$OUT/robolab_s$k; vp=$((BP + 50 + k)); mkdir -p "$SH/volo"
  echo "num_runs=$NR executor=$EXECUTOR instruction_type=$IT planner=$PLANNER gpu=$g" > "$SH/run.info"
  XPID=0; VPID=0      # pids of the servers this script starts for the stack (0 = none: external server, no proxy)
  if [ "$EXECUTOR" = pi05 ]; then XH=127.0.0.1 XP=$((BP + 20 + k)); start "pi05_s$k" bash "$R/scripts/serve_pi05.sh" "$g" "$XP"; XPID=$!
  else hp=${CS[$((k % ${#CS[@]}))]}; XH=${hp%:*} XP=${hp#*:}; fi
  CLIENT=(--headless --device cuda:0 --num-envs 1 --num-runs "$NR" --video-mode "${VIDEO_MODE:-sensor}"
          --instruction-type "$IT" --output-folder-name "$RO" --task $(cut -f1 "$OUT/tasks_s$k.txt"))
  if [ "$PLANNER" = none ]; then
    RUNNER=$([ "$EXECUTOR" = pi05 ] && echo "policies/pi0_family/run.py --policy pi05" || echo policies/cosmos3/run.py)
    CMD=($RUNNER --remote-host "$XH" --remote-port "$XP" "${CLIENT[@]}")
  else
    start "volo_s$k" env VLM_API_KEY=none "$VOLO_BIN" --env robolab --client-protocol "$PROTO" \
      --frontend openpi-ws --backend openpi-ws --vla-host "$XH" --vla-port "$XP" --host 127.0.0.1 --port "$vp" \
      --mode next_goal --next-goal-template v1_freeform --next-goal-max-history 5 --check-interval "$CHECK" \
      --next-goal-wrist --next-goal-history-width 320 \
      --vlm-model "$NAME" --vlm-base-url "$URL" --vlm-temperature 0.0 --enable-gt-metrics --gt-metric-types all \
      --log-dir "$SH/volo" --robolab-output-dir "$RO"
    VPID=$!
    RUNNER=$([ "$EXECUTOR" = pi05 ] && echo policies/volo/run.py || echo "$R/insync_robolab/volo_cosmos3_view.py")
    CMD=($RUNNER --policy "$EXECUTOR" --remote-host 127.0.0.1 --remote-port "$vp" --enable-gt-state "${CLIENT[@]}")
  fi
  # the stack: wait for its servers (not past their exit, nor longer than SERVER_WAIT_S), run the client over the
  # shard, kill it if its log stalls
  start "stack_s$k" bash -c '
    cd "$1"; shift; LOGF=$1 XH=$2 XP=$3 VP=$4 STALL=$5 XPID=$6 VPID=$7 WAIT=$8; shift 8
    wait_port() {  # <host> <port> <pid of the server, 0 = not ours> <what>
      local t=0
      until (exec 3<>/dev/tcp/$1/$2) 2>/dev/null; do
        if [ "$3" != 0 ] && ! kill -0 "$3" 2>/dev/null; then echo "exit no_$4 (its process exited before $1:$2 answered)"; exit 1; fi
        if [ "$t" -ge "$WAIT" ]; then echo "exit no_$4 ($1:$2 did not answer within $WAIT s)"; exit 1; fi
        sleep 5; t=$((t + 5))
      done
    }
    wait_port "$XH" "$XP" "$XPID" executor_server
    [ "$VP" = 0 ] || wait_port 127.0.0.1 "$VP" "$VPID" volo_proxy
    CUDA_VISIBLE_DEVICES='"$g"' OMNI_KIT_ACCEPT_EULA=Y "$@" > "$LOGF" 2>&1 & c=$!
    while kill -0 $c 2>/dev/null; do sleep 60
      [ $(( $(date +%s) - $(stat -c %Y "$LOGF") )) -gt "$STALL" ] && { kill -9 $c; echo "exit stalled"; exit 1; }; done
    wait $c; echo "exit $?"' _ "$ROBOLAB_DIR" "$OUT/logs/client_s$k.log" "$XH" "$XP" \
      "$([ "$PLANNER" = none ] && echo 0 || echo $vp)" "$STALL_S" "$XPID" "$VPID" "$WAIT_S" \
      "$ROBOLAB_PY" "$R/insync_robolab/fast_env.py" "${CMD[@]}"
done
echo "launched $K stacks; logs in $OUT/logs"

# finish: wait for every client, stop the servers, judge and summarize
while [ "$(grep -l '^exit' "$OUT"/logs/stack_s*.log 2>/dev/null | wc -l)" -lt "$K" ]; do sleep 60; done
grep -H '^exit' "$OUT"/logs/stack_s*.log
bash "$0" --stop > /dev/null 2>&1 || true
if [ "$PLANNER" != none ]; then
  "$ROBOLAB_PY" "$R/insync_robolab/score_v5.py" "$OUT" --out "$OUT/decisions_v5.jsonl" > "$OUT/logs/score_v5.log"
fi
( cd "$ROBOLAB_DIR" && "$ROBOLAB_PY" "$R/insync_robolab/summarize.py" "$OUT" --train-tasks "$R/configs/tasks_train23.txt" ) | tee "$OUT/metrics.json"
if grep -q '^exit no_' "$OUT"/logs/stack_s*.log; then
  echo "some stacks never ran (the 'exit no_...' lines above): the metrics cover only the other shards" >&2; exit 1
fi
# a client that stalled or crashed leaves its shard short
EPS=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["all"]["episodes"])' "$OUT/metrics.json")
WANT=$((NR * $(cat "$OUT"/tasks_s*.txt | grep -c .)))
if [ "$EPS" != "$WANT" ]; then
  echo "$EPS of $WANT episodes were recorded (see the exit lines above and $OUT/logs/client_s*.log): the metrics cover only those" >&2
  exit 1
fi

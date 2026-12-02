#!/usr/bin/env bash
# Environment pools of one RL run on this RTX node: one pool.py per entry of SIM_GPUS and, for pi0.5, one batched pi0.5
# server per distinct GPU in PI05_GPUS. The reward is computed in the pools (ARM sets lambda). Prints LL_POOL_URLS.
#   RUN=grpo ARM=grpo SIM_GPUS="0 1 2 3" PI05_GPUS="4 4 5 5" bash launch_pools.sh
#   EXECUTOR=cosmos3 COSMOS3_SERVERS=host:port,... RUN=... ARM=... SIM_GPUS="0 1" bash launch_pools.sh
#   RUN=... bash launch_pools.sh --stop    (on the node that launched; returns when the processes have exited)
# SIM_GPUS and PI05_GPUS take spaces or commas. Options: PORT (18900), PI05_PORT (8020), PI05_MEM_FRACTION
# (scripts/serve_pi05.sh), TASKS (configs/tasks_train23.txt), POOL_BIND (127.0.0.1, or a private address; never a
# public one), POOL_READY_TIMEOUT_S (3600), STOP_WAIT_S (60).
# State and logs: $WORK_DIR/pools/<RUN>/<short hostname>/.
# Frames older than 6 h and recorder files older than 2 h of this RUN are deleted while its pools run.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
[ -z "${INSYNC_ENV:-}" ] || source "$INSYNC_ENV"
: "${RUN:?RUN=<run name>}" "${WORK_DIR:?}"
STATE=$WORK_DIR/pools/$RUN/$(hostname -s)
# Is any process of the recorded group $1 still running? A zombie has exited: it holds no port and no GPU memory, and
# where nothing reaps orphans (a container without an init process) it would otherwise count as alive for ever.
running() {
  if command -v ps > /dev/null; then ps -eo pgid=,stat= | awk -v g="$1" '$1 == g && $2 !~ /^Z/ { f = 1 } END { exit !f }'
  else kill -0 -- -"$1" 2>/dev/null; fi
}
if [ "${1:-}" = --stop ]; then
  [ -f "$STATE/pids" ] || { echo "no launch of RUN=$RUN is recorded for this node ($STATE/pids); run --stop on the node that launched"; exit 1; }
  while read -r pid what; do kill -- -"$pid" 2>/dev/null && echo "stopping $what"; done < "$STATE/pids"
  # the signal is not instant (the simulator takes a while to shut down) and a launch refuses ports that still answer:
  # return when every recorded process group is gone, or name the ones left after STOP_WAIT_S
  t=0
  while :; do
    left=()
    while read -r pid what; do ! running "$pid" || left+=("$what (kill -9 -- -$pid)"); done < "$STATE/pids"
    [ ${#left[@]} -gt 0 ] || exit 0
    [ "$t" -lt "${STOP_WAIT_S:-60}" ] || break
    sleep 1; t=$((t + 1))
  done
  echo "still running ${STOP_WAIT_S:-60} s after the signal (a launch on the same ports is refused while they answer):"
  printf '  %s\n' "${left[@]}"
  exit 1
fi
: "${ARM:?ARM=grpo|insync}" "${SIM_GPUS:?}" "${ROBOLAB_DIR:?}" "${ROBOLAB_PY:?}"
case "$ARM" in grpo) LAM=0 ;; insync) LAM=0.25 ;; *) echo "ARM must be grpo or insync"; exit 2 ;; esac
EXECUTOR=${EXECUTOR:-pi05}
TASKS=${TASKS:-$R/configs/tasks_train23.txt}; PORT=${PORT:-18900}; PI05_PORT=${PI05_PORT:-8020}
if [ ! -f "$TASKS" ] && [ -f "$R/$TASKS" ]; then TASKS=$R/$TASKS; fi
[ -f "$TASKS" ] || { echo "TASKS=$TASKS: no such file"; exit 2; }
TASKS=$(realpath "$TASKS")                       # pool.py runs from the RoboLab checkout
BIND=${POOL_BIND:-127.0.0.1}
read -ra SG <<< "${SIM_GPUS//,/ }"
live=0; [ -f "$STATE/pids" ] && while read -r pid _; do running "$pid" && live=1; done < "$STATE/pids"
[ "$live" = 0 ] || { echo "RUN=$RUN still has live processes from an earlier launch; stop them first: RUN=$RUN bash $0 --stop"; exit 1; }
listening() { (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null; }
in_use() { echo "$1 port $2 is already in use on this node (pools of another RUN? stop them: RUN=<that run> bash $0 --stop), or set $3"; exit 1; }

# checks that need no process: executor settings, executor servers reachable, our ports free
if [ "$EXECUTOR" = pi05 ]; then
  : "${PI05_GPUS:?PI05_GPUS: one pi0.5 GPU per pool}"; read -ra PG <<< "${PI05_GPUS//,/ }"
  [ ${#PG[@]} = ${#SG[@]} ] || { echo "SIM_GPUS and PI05_GPUS need one entry per pool"; exit 2; }
  for k in $(seq 0 $(($(printf '%s\n' "${PG[@]}" | sort -u | wc -l) - 1))); do
    ! listening 127.0.0.1 $((PI05_PORT + k)) || in_use pi0.5 $((PI05_PORT + k)) PI05_PORT
  done
elif [ "$EXECUTOR" = cosmos3 ]; then
  : "${COSMOS3_SERVERS:?COSMOS3_SERVERS=host:port[,host:port...] (scripts/serve_cosmos3.sh)}"
  for hp in ${COSMOS3_SERVERS//,/ }; do   # a pool waits forever for a listed server that refuses the connection
    listening "${hp%:*}" "${hp##*:}" || { echo "cosmos3 server $hp not reachable (start scripts/serve_cosmos3.sh first)"; exit 1; }
  done
else
  echo "EXECUTOR must be pi05 or cosmos3"; exit 2
fi
for i in "${!SG[@]}"; do ! listening "$BIND" $((PORT + i)) || in_use pool $((PORT + i)) PORT; done

mkdir -p "$STATE/logs" "$WORK_DIR/frames"; : > "$STATE/pids"
start() { local name=$1; shift; setsid nohup "$@" > "$STATE/logs/$name.log" 2>&1 < /dev/null & echo "$! $name" >> "$STATE/pids"; }

declare -A QPORT=() QPID=()
if [ "$EXECUTOR" = pi05 ]; then
  for g in "${PG[@]}"; do
    [ -n "${QPORT[$g]:-}" ] && continue
    QPORT[$g]=$((PI05_PORT + ${#QPORT[@]})); start "pi05_${QPORT[$g]}" bash "$R/scripts/serve_pi05.sh" "$g" "${QPORT[$g]}" batch
    QPID[${QPORT[$g]}]=$!
  done
  for p in "${QPORT[@]}"; do
    until listening 127.0.0.1 "$p"; do
      kill -0 "${QPID[$p]}" 2>/dev/null || { echo "pi0.5 server on port $p exited; see $STATE/logs/pi05_$p.log"; exit 1; }
      sleep 5
    done
  done
fi

URLS=""; declare -A POOL_PID=(); FD=()
for i in "${!SG[@]}"; do
  p=$((PORT + i))
  if [ "$EXECUTOR" = pi05 ]; then EXE=(--executor pi05 --executor-port "${QPORT[${PG[$i]}]}")
  else EXE=(--executor cosmos3 --executor-servers "$COSMOS3_SERVERS"); fi
  start "pool_$p" env CUDA_VISIBLE_DEVICES="${SG[$i]}" OMNI_KIT_ACCEPT_EULA=Y "$ROBOLAB_PY" "$R/insync_robolab/pool.py" \
    --robolab "$ROBOLAB_DIR" --port "$p" --bind "$BIND" --tasks "$TASKS" --frames-dir "$WORK_DIR/frames/${RUN}_p$p" \
    --lam "$LAM" "${EXE[@]}" --headless --device cuda:0
  POOL_PID[$p]=$!
  URLS="$URLS${URLS:+,}http://$BIND:$p"; FD+=("${RUN}_p$p")
done
# frames reach the trainer inline; keep only the last 6 h of THIS run's pools on disk (audits), and none of their
# recorder hdf5 older than 2 h (pool.py writes them to frames/robolab_output/<frames dir name>)
start cleaner bash -c 'W=$1; shift
  while true; do
    for d in "$@"; do
      [ ! -d "$W/frames/$d" ] || find "$W/frames/$d" -name "*.jpg" -mmin +360 -delete
      [ ! -d "$W/frames/robolab_output/$d" ] || find "$W/frames/robolab_output/$d" -name "*.hdf5" -mmin +120 -delete
    done; sleep 1800
  done' _ "$WORK_DIR" "${FD[@]}"
# wait for every pool; a pool that exited (bad flag, missing file, simulator error) or never comes up ends the wait
for i in "${!SG[@]}"; do
  p=$((PORT + i))
  until curl -s -m 5 "http://$BIND:$p/health" | grep -q '"config"'; do
    if ! kill -0 "${POOL_PID[$p]}" 2>/dev/null; then
      echo "pool on port $p exited; end of $STATE/logs/pool_$p.log:"; tail -n 20 "$STATE/logs/pool_$p.log"
      echo "stop the rest with: RUN=$RUN bash $0 --stop"; exit 1
    fi
    if [ "$SECONDS" -ge "${POOL_READY_TIMEOUT_S:-3600}" ]; then
      echo "pool on port $p not ready after ${POOL_READY_TIMEOUT_S:-3600} s (see $STATE/logs/pool_$p.log); stop with: RUN=$RUN bash $0 --stop"; exit 1
    fi
    sleep 10
  done
  echo "ready http://$BIND:$p"
done
echo "LL_POOL_URLS=$URLS"

#!/bin/bash
# EB-ALFRED evaluation: 300 episodes (6 subsets x 50), no in-context examples (n_shots=0), greedy JSON-schema
# decoding, thinking off, deterministic physics; writes <OUT>/summary.json (SR, viol_per_100_actions = the reported
# inconsistency rate, pct_actions, bootstrap CIs).
#
#   MODEL_DIR=<merged model> OUT=<new dir> EB_ROOT=<patched EmbodiedBench> PYBIN=<embench python> \
#   VLLM=<vllm executable> VLLM_GPUS=0,1 X_DISPLAYS=1.0 bash scripts/eval_alfred.sh
#
# One single-sequence vLLM server per entry of VLLM_GPUS (no prefix cache), each shard pinned to one server, so greedy
# output never depends on batching. Every shard runs one THOR on its own tile of an X screen (EB_X_SLOT): the 36 shards
# need 36 free tiles on the screens of X_DISPLAYS, which must not be screens a running pool uses.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL_DIR:?}" "${OUT:?}" "${EB_ROOT:?}" "${PYBIN:?}" "${VLLM:?}"
EB_ROOT=$(cd "$EB_ROOT" && pwd) || exit 1
# the probe log, deterministic physics and the RoboAgent-* routing come from the EmbodiedBench patch
st=$(bash "$HERE/patches/apply.sh" --eb "$EB_ROOT" --check)
echo "$st" | grep -qx 'embodiedbench: applied' || { echo "$st"; echo "patch EmbodiedBench first: patches/apply.sh --eb $EB_ROOT"; exit 1; }
VLLM_GPUS=${VLLM_GPUS:-0}
X_DISPLAYS=${X_DISPLAYS:-1.0}
SHARDS=${SHARDS:-6}                      # workers per subset
PORT=${PORT:-8420}
SHARE=${SHARE:-0.45}                     # vLLM memory share per server
SUBSETS="base long_horizon common_sense complex_instruction spatial visual_appearance"
NAME=RoboAgent-insync-$(basename "$OUT")   # EmbodiedBench routes RoboAgent-* to remote_url with json_schema decoding
case "$NAME" in *claude*|*gemini*|*gpt*|*qwen*|*Qwen*|*InternVL*) echo "served name $NAME would change EmbodiedBench's request path"; exit 1;; esac
OUT=$(realpath -m "$OUT")   # the shards run from $EB_ROOT: a relative OUT must not move with the cd
# the probe logs are appended to, so leftovers of an interrupted run would be scored together with this one
compgen -G "$OUT/probe_*.jsonl" > /dev/null && { echo "$OUT already has probe logs: use a new OUT"; exit 1; }
mkdir -p "$OUT"

# servers and shards run in their own sessions: stop them on any exit (a failed start, an interrupt), not only at the end
SERVERS=(); WORKERS=(); PORTS=()
cleanup() { for p in ${WORKERS[@]+"${WORKERS[@]}"} ${SERVERS[@]+"${SERVERS[@]}"}; do kill -- -$p 2>/dev/null; done; }
trap cleanup EXIT; trap 'exit 130' INT TERM

IFS=',' read -r -a GPUS <<< "$VLLM_GPUS"
for i in "${!GPUS[@]}"; do
  P=$((PORT + i)); PORTS+=($P)
  curl -s -m 3 "http://127.0.0.1:$P/v1/models" > /dev/null && { echo "port $P already answers (another evaluation?): set PORT"; exit 1; }
  TRITON_CACHE_AUTOTUNING=1 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=${GPUS[$i]} setsid \
    "$VLLM" serve "$MODEL_DIR" --served-model-name "$NAME" --host 127.0.0.1 --port $P \
    --gpu-memory-utilization $SHARE --max-num-seqs 1 --no-enable-prefix-caching \
    --max-model-len 12288 --limit-mm-per-prompt.image 2 > "$OUT/vllm_$P.log" 2>&1 &
  SERVERS+=($!)
  # servers sharing a GPU must start one after another (vLLM sizes its share against free memory)
  until curl -s -m 3 "http://127.0.0.1:$P/v1/models" | grep -q "$NAME"; do
    kill -0 ${SERVERS[$i]} 2>/dev/null || { echo "vLLM on port $P failed, see $OUT/vllm_$P.log"; exit 1; }
    sleep 10
  done
done
echo "servers up on ports ${PORTS[*]}"

IFS=',' read -r -a DISPS <<< "$X_DISPLAYS"
w=0
cd "$EB_ROOT"
for S in $SUBSETS; do
  for SH in $(seq 0 $((SHARDS - 1))); do
    remote_url="http://localhost:${PORTS[$((w % ${#PORTS[@]}))]}/v1" OPENAI_API_KEY=EMPTY PYTHONUNBUFFERED=1 \
    EB_DISABLE_THINKING=1 EB_DETERMINISTIC_PHYSICS=1 EB_MAX_EPISODE_ERRORS=3 \
    EB_X_DISPLAY=${DISPS[$((w % ${#DISPS[@]}))]} EB_X_SLOT=$((w / ${#DISPS[@]})) \
    EB_PROBE_LOG="$OUT/probe_${S}_s$SH.jsonl" \
      setsid "$PYBIN" -m embodiedbench.main env=eb-alf model_name="$NAME" exp_name="$(basename "$OUT")_${S}_s$SH" \
      eval_sets=[$S] n_shots=0 "+selected_indexes=[$(seq -s, $SH $SHARDS 49)]" > "$OUT/worker_${S}_s$SH.log" 2>&1 &
    WORKERS+=($!); w=$((w + 1)); sleep 2
  done
done
for p in "${WORKERS[@]}"; do wait $p || echo "a shard exited with an error (see $OUT/worker_*.log)"; done
WORKERS=()
for p in "${SERVERS[@]}"; do kill -- -$p 2>/dev/null; done
SERVERS=()

# a probe row that could not be written would silently change the scores
if grep -l 'EB_PROBE_LOG write failed' "$OUT"/worker_*.log; then echo "probe log incomplete in the shards above: not scored"; exit 1; fi
# an episode abandoned after EB_MAX_EPISODE_ERRORS simulator errors is scored as a failed task
N_ABANDONED=$(cat "$OUT"/worker_*.log | grep -c 'Episode abandoned after')
[ "$N_ABANDONED" = 0 ] || echo "WARNING: $N_ABANDONED episodes were abandoned after simulator errors and count as failures in SR (grep 'Episode abandoned' $OUT/worker_*.log)"
cat "$OUT"/probe_*_s*.jsonl > "$OUT/probe_all.jsonl"
cd "$HERE" && "$PYBIN" -m insync_eb.score "$OUT/probe_all.jsonl" --expect 300 --bootstrap 2000 --out "$OUT/summary.json" \
  > "$OUT/score.log" && python3 -c "import json; s = json.load(open('$OUT/summary.json')); b = s['bootstrap']
print('SR', s['SR'], b['SR']['ci_95'], '| inconsistency (viol./100 actions)', s['viol_per_100_actions'],
      b['viol_per_100_actions']['ci_95'], '| % actions with a violation', s['pct_actions'], b['pct_actions']['ci_95'])"

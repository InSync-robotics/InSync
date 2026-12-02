#!/bin/bash
# EB-Habitat evaluation of an EB-ALFRED planner (no Habitat training): 300 episodes (6 subsets x 50), EmbodiedBench's
# standard 10-shot prompt, greedy JSON-schema decoding, thinking off. Habitat renders headless (EGL); no X server needed.
#
#   MODEL_DIR=<merged model> TAG=<name> EB_ROOT=<patched EmbodiedBench with Habitat> PYBIN=<python with habitat_sim> \
#   VLLM=<vllm executable> VLLM_GPUS=0 SIM_GPUS=0 bash scripts/eval_habitat.sh
#
# Writes $EB_ROOT/running/eb_habitat/RoboAgent-insync-<TAG>_hab_<TAG>/summary.json (SR, verifier.viol_per_100_actions).
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL_DIR:?}" "${TAG:?}" "${EB_ROOT:?}" "${PYBIN:?}" "${VLLM:?}"
EB_ROOT=$(cd "$EB_ROOT" && pwd) || exit 1
# the probe log, deterministic physics and the RoboAgent-* routing come from the EmbodiedBench patch
st=$(bash "$HERE/patches/apply.sh" --eb "$EB_ROOT" --check)
echo "$st" | grep -qx 'embodiedbench: applied' || { echo "$st"; echo "patch EmbodiedBench first: patches/apply.sh --eb $EB_ROOT"; exit 1; }
VLLM_GPUS=${VLLM_GPUS:-0}
SIM_GPUS=${SIM_GPUS:-$VLLM_GPUS}         # renderer GPUs, round-robin over shards (~1.4 GB each)
PORT=${PORT:-8440}
SHARE=${SHARE:-0.30}                     # vLLM memory share (0.45 for Gemma's larger weights)
CHUNK=${CHUNK:-10}                       # episodes per shard
NAME=RoboAgent-insync-$TAG
EXP=hab_$TAG
RUN=$EB_ROOT/running/eb_habitat/${NAME}_$EXP
SUBSETS="base common_sense complex_instruction long_horizon spatial_relationship visual_appearance"
case "$NAME" in *claude*|*gemini*|*gpt*|*qwen*|*Qwen*|*InternVL*) echo "served name $NAME would change EmbodiedBench's request path"; exit 1;; esac
[ -e "$RUN" ] && { echo "$RUN exists; move it aside first"; exit 1; }
LOG=$(mktemp -d)
echo "server and shard logs in $LOG"

# servers and shards run in their own sessions: stop them on any exit (a failed start, an interrupt), not only at the end
SERVERS=(); WORKERS=(); PORTS=()
cleanup() { for p in ${WORKERS[@]+"${WORKERS[@]}"} ${SERVERS[@]+"${SERVERS[@]}"}; do kill -- -$p 2>/dev/null; done; }
trap cleanup EXIT; trap 'exit 130' INT TERM

IFS=',' read -r -a GPUS <<< "$VLLM_GPUS"; IFS=',' read -r -a SGPUS <<< "$SIM_GPUS"
for i in "${!GPUS[@]}"; do
  P=$((PORT + i)); PORTS+=($P)
  curl -s -m 3 "http://127.0.0.1:$P/v1/models" > /dev/null && { echo "port $P already answers (another evaluation?): set PORT"; exit 1; }
  TRITON_CACHE_AUTOTUNING=1 VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=${GPUS[$i]} setsid \
    "$VLLM" serve "$MODEL_DIR" --served-model-name "$NAME" --host 127.0.0.1 --port $P \
    --gpu-memory-utilization $SHARE --max-num-seqs 1 --no-enable-prefix-caching \
    --max-model-len 12288 --limit-mm-per-prompt.image 2 > "$LOG/vllm_$P.log" 2>&1 &
  SERVERS+=($!)
  until curl -s -m 3 "http://127.0.0.1:$P/v1/models" | grep -q "$NAME"; do
    kill -0 ${SERVERS[$i]} 2>/dev/null || { echo "vLLM on port $P failed, see $LOG/vllm_$P.log"; exit 1; }
    sleep 10
  done
done

cd "$EB_ROOT"
w=0
for S in $SUBSETS; do
  for START in $(seq 0 $CHUNK 49); do
    remote_url="http://localhost:${PORTS[$((w % ${#PORTS[@]}))]}/v1" OPENAI_API_KEY=EMPTY EB_DISABLE_THINKING=1 \
    CUDA_VISIBLE_DEVICES=${SGPUS[$((w % ${#SGPUS[@]}))]} MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONUNBUFFERED=1 \
    PYTHONPATH=$EB_ROOT${PYTHONPATH:+:$PYTHONPATH} \
      setsid env -u DISPLAY "$PYBIN" -m embodiedbench.main env=eb-hab model_name="$NAME" exp_name=$EXP eval_sets=[$S] \
      n_shots=10 +start_epi_index=$START +end_epi_index=$((START + CHUNK)) > "$LOG/worker_${S}_$START.log" 2>&1 &
    WORKERS+=($!); w=$((w + 1)); sleep 3
  done
done
for p in "${WORKERS[@]}"; do wait $p || echo "a shard exited with an error (logs in $LOG)"; done
WORKERS=()
for p in "${SERVERS[@]}"; do kill -- -$p 2>/dev/null; done
SERVERS=()

cd "$HERE" && "$PYBIN" -m insync_eb.habitat_score --run "$RUN" --expect 300 --out "$RUN/summary.json" > "$LOG/score.log" \
  && python3 -c "import json; s = json.load(open('$RUN/summary.json')); b = s['bootstrap']
print('SR', s['SR'], b['SR']['ci_95'], '| violations / 100 actions', s['verifier']['viol_per_100_actions'], b['viol_per_100_actions']['ci_95'])"

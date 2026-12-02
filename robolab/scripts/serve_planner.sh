#!/usr/bin/env bash
# Planner (Qwen3.5-4B or a merged RL checkpoint) behind an OpenAI-compatible vLLM endpoint, as in every evaluation:
# thinking off at the server (VoLo cannot send chat-template kwargs), up to 5 history + 2 current images per call.
# Decoding is greedy (VoLo sends temperature 0).
#   bash serve_planner.sh <gpu> <port> <hf model dir> <served name>
set -euo pipefail
[ -z "${INSYNC_ENV:-}" ] || source "$INSYNC_ENV"
: "${VLLM_BIN:?}"
GPU=${1:?gpu}; PORT=${2:?port}; MODEL=${3:?model dir}; NAME=${4:?served name}
export CUDA_VISIBLE_DEVICES=$GPU VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false
exec "$VLLM_BIN" serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization "${PLANNER_MEM_UTIL:-0.5}" --max-model-len 16384 --max-num-seqs 4 \
  --limit-mm-per-prompt.image 8 --default-chat-template-kwargs '{"enable_thinking": false}'

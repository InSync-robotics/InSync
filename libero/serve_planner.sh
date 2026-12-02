#!/usr/bin/env bash
# Serve a planner (Qwen3.5-4B or a trained checkpoint) with vLLM's OpenAI API for libero_eval.py --planner-url.
# usage: bash serve_planner.sh <gpu> <port> <model dir or HF id> <served name> [gpu_mem_util]
#   VLLM: vllm executable (default: vllm on PATH)
set -euo pipefail
GPU=${1:?gpu}; PORT=${2:?port}; MODEL=${3:?model}; NAME=${4:?served name}; UTIL=${5:-0.80}
export CUDA_VISIBLE_DEVICES=$GPU
export VLLM_USE_FLASHINFER_SAMPLER=0 TRITON_CACHE_AUTOTUNING=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
exec ${VLLM:-vllm} serve "$MODEL" \
  --served-model-name "$NAME" --port "$PORT" --host 127.0.0.1 \
  --gpu-memory-utilization "$UTIL" --max-model-len 16384 --max-num-seqs 16 \
  --limit-mm-per-prompt.image 8 \
  --default-chat-template-kwargs '{"enable_thinking": false}'

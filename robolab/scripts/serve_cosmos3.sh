#!/usr/bin/env bash
# Frozen Cosmos3-Nano-Policy-DROID (nvidia/Cosmos3-Nano-Policy-DROID) with cosmos-framework's RoboLab policy server
# (OpenPI websocket protocol). ~33 GB peak; one request at a time (~2.3 s per 32-step chunk on an A100), so throughput
# scales with the number of servers. Keep the released sampler settings.
#   bash serve_cosmos3.sh <gpu> <port> [bind address, default 127.0.0.1]
set -euo pipefail
[ -z "${INSYNC_ENV:-}" ] || source "$INSYNC_ENV"
: "${COSMOS_FRAMEWORK:?}"
GPU=${1:?gpu}; PORT=${2:?port}; HOST=${3:-127.0.0.1}
PY=${COSMOS_PY:-$COSMOS_FRAMEWORK/.venv/bin/python}
export CUDA_VISIBLE_DEVICES=$GPU LD_LIBRARY_PATH=     # cosmos-framework's setup clears it (system CUDA libs conflict)
cd "$COSMOS_FRAMEWORK"
exec "$PY" -m cosmos_framework.scripts.action_policy_server_robolab --host "$HOST" --port "$PORT"

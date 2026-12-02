#!/usr/bin/env bash
# Frozen pi0.5 (openpi pi05_droid_jointpos) websocket server.
#   bash serve_pi05.sh <gpu> <port> [batch]     batch = the batched server the RL pools use; default = openpi's own (eval)
# The batched server binds 127.0.0.1. openpi's own serve_policy.py listens on ALL interfaces without authentication:
# firewall its port (scripts/eval.sh uses BASE_PORT+20+k).
set -euo pipefail
[ -z "${INSYNC_ENV:-}" ] || source "$INSYNC_ENV"
: "${OPENPI_DIR:?}" "${OPENPI_PY:?}" "${PI05_CKPT:?}"
GPU=${1:?gpu}; PORT=${2:?port}; MODE=${3:-plain}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -d "$PI05_CKPT/params" ] || { echo "no params/ under $PI05_CKPT" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=${PI05_MEM_FRACTION:-0.42}
if [ "$MODE" = batch ]; then
  exec "$OPENPI_PY" "$HERE/../insync_robolab/pi05_batch_server.py" --port "$PORT" --config pi05_droid_jointpos --dir "$PI05_CKPT"
fi
cd "$OPENPI_DIR"
exec "$OPENPI_PY" scripts/serve_policy.py --port "$PORT" policy:checkpoint --policy.config=pi05_droid_jointpos --policy.dir="$PI05_CKPT"

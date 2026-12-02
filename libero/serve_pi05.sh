#!/usr/bin/env bash
# Serve the frozen pi0.5 LIBERO policy: openpi `scripts/serve_policy.py --env LIBERO` (config pi05_libero, README.md).
# usage: OPENPI_DIR=<openpi checkout> bash serve_pi05.sh <gpu> [port]
#   OPENPI_PYTHON: python of the openpi environment (default: `uv run` inside OPENPI_DIR)
set -euo pipefail
GPU=${1:?gpu}; PORT=${2:-8000}
cd "${OPENPI_DIR:?set OPENPI_DIR to the openpi checkout}"
export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.42}
exec ${OPENPI_PYTHON:-uv run} scripts/serve_policy.py --port "$PORT" --env LIBERO

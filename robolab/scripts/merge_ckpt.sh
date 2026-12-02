#!/usr/bin/env bash
# FSDP checkpoint -> HF model (for serving, evaluation, or as the InSync init).
#   bash merge_ckpt.sh <run name> <step> <out dir>
set -euo pipefail
[ -z "${INSYNC_ENV:-}" ] || source "$INSYNC_ENV"
: "${VERL_PY:?}" "${WORK_DIR:?}"
RUN=${1:?run}; STEP=${2:?step}; OUT=${3:?out dir}
D=$WORK_DIR/ckpt/$RUN/ckpts_keep/global_step_$STEP
[ -d "$D/actor" ] || D=$WORK_DIR/ckpt/$RUN/ckpts/global_step_$STEP
exec "$VERL_PY" -m verl.model_merger merge --backend fsdp --local_dir "$D/actor" --target_dir "$OUT"

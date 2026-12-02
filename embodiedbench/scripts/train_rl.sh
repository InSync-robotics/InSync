#!/bin/bash
# RL of the planner with verl GRPO (train env, patched; see patches/apply.sh). The reward lives in the environment pool:
# InSync or GRPO is chosen when starting the pool (--lam 0.5 / 0), and LAM repeats that value (checked against it).
#
#   MODEL_CFG=configs/qwen3.5-4b.env MODEL=<SFT model> DATA=<dir with train.parquet, train_val.parquet> \
#   OUT=<run dir> LAM=<the pool's --lam> CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_rl.sh [extra hydra overrides]
#
# Checkpoints go to $OUT/ckpts every SAVE_FREQ steps. A rerun with the same OUT resumes from the latest one and must
# repeat LAM, INSYNC_CREDIT and ROLLOUT (recorded in $OUT/run_settings). What it checks before training: TRAINING.md,
# Troubleshooting.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "${MODEL_CFG:?set MODEL_CFG, e.g. configs/qwen3.5-4b.env}"
: "${MODEL:?SFT model dir}" "${DATA:?dir with train.parquet and train_val.parquet}" "${OUT:?run dir}"
: "${CUDA_VISIBLE_DEVICES:?GPUs for the trainer}" "${LAM:?set LAM to the --lam of the pool: 0.5 for InSync, 0 for GRPO}"
case "$LAM" in ''|*[!0-9.]*) echo "LAM=$LAM: the pool's --lam, a number (0.5 for InSync, 0 for GRPO)"; exit 2 ;; esac
# credit over turns (patches/verl-0.9.1.patch): turn (default) or episode
INSYNC_CREDIT=${INSYNC_CREDIT:-turn}
case "$INSYNC_CREDIT" in episode|turn) ;; *) echo "INSYNC_CREDIT=$INSYNC_CREDIT: use episode or turn"; exit 2 ;; esac
NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
POOL_PORT=${POOL_PORT:-18765}
SAVE_FREQ=${SAVE_FREQ:-10}
mkdir -p "$OUT"

case "$ROLLOUT" in
  multiturn) LOOP=eb_alfred_multiturn ;;
  singleturn) LOOP=eb_alfred_singleturn ;;
  *) echo "ROLLOUT=$ROLLOUT: use multiturn or singleturn"; exit 2 ;;
esac
SCHEMA=$HERE/configs/plan_schema.json   # EmbodiedBench's plan schema, written by patches/apply.sh --eb
if [ "$GUIDED_JSON" = 1 ] && [ ! -f "$SCHEMA" ]; then
  echo "GUIDED_JSON=1 needs $SCHEMA: generate it with patches/apply.sh --eb <EmbodiedBench>"; exit 1
fi
# the advantage, the update schedule and the JSON grammar all live in the patches: never train on a stock verl
bash "$HERE/patches/apply.sh" --venv "$(python -c 'import sys; print(sys.prefix)')" --check \
  || { echo "verl / vLLM are not patched in this environment: run patches/apply.sh --venv <train venv>"; exit 1; }
HEALTH=$(curl -sf "localhost:$POOL_PORT/health") || { echo "no environment pool on port $POOL_PORT"; exit 1; }
python - "$HEALTH" "$ROLLOUT" "$LAM" "${ALLOW_DEAD_WORKERS:-0}" << 'PY'
import json, sys
h, rollout, lam, allow_dead = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
if rollout == "multiturn" and h["session_workers"] <= 0:
    sys.exit(f"the pool has no session workers, ROLLOUT=multiturn needs them (start it without --session-workers 0): {h}")
if rollout == "singleturn" and h["workers"] - h["session_workers"] <= 0:
    sys.exit(f"the pool has no /score workers, ROLLOUT=singleturn needs them (start it with --session-workers 1): {h}")
dead = h["workers"] - h["workers_live"]
if dead and h["workers_live"] <= 0:
    sys.exit(f"all {h['workers']} workers of the pool have died: restart the pool")
if dead and not allow_dead:
    sys.exit(f"{dead} of the pool's {h['workers']} workers have died: restart the pool, "
             "or set ALLOW_DEAD_WORKERS=1 to train on the ones that are left")
if dead:
    print(f"[pool] warning: {dead} of {h['workers']} workers have died (ALLOW_DEAD_WORKERS=1): training on the rest",
          file=sys.stderr)
if float(h["lam"]) != float(lam):
    sys.exit(f"LAM={lam}, but the pool was started with --lam {h['lam']}")
PY
echo "[pool] $HEALTH" | tee -a "$OUT/train.log"
# a resume must train the same experiment: LAM, INSYNC_CREDIT and ROLLOUT are not part of verl's checkpoint
SETTINGS="LAM=$(python -c 'import sys; print(float(sys.argv[1]))' "$LAM") INSYNC_CREDIT=$INSYNC_CREDIT ROLLOUT=$ROLLOUT"
if [ ! -f "$OUT/run_settings" ]; then echo "$SETTINGS" > "$OUT/run_settings"
elif [ "$(cat "$OUT/run_settings")" != "$SETTINGS" ]; then
  echo "$OUT was started with $(cat "$OUT/run_settings"); this launch has $SETTINGS: repeat them, or use a new OUT"; exit 1
fi
LOGGER='[console]'; [ -n "${WANDB_PROJECT:-}" ] && LOGGER='[console,wandb]'

export PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
export MT_POOL_URL=http://localhost:$POOL_PORT
export INSYNC_CREDIT
export VERL_STRUCTURED_JSON=$([ "$GUIDED_JSON" = 1 ] && echo "$SCHEMA" || true)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=False \
  algorithm.filter_groups.enable=True \
  algorithm.filter_groups.metric=seq_final_reward \
  algorithm.filter_groups.max_inflight_gen_batches=3 \
  data.train_files="$DATA/train.parquet" \
  data.val_files="$DATA/train_val.parquet" \
  data.train_batch_size=8 \
  data.max_prompt_length=8192 \
  data.max_response_length=1280 \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  '+ray_kwargs.ray_init.object_store_memory=10000000000' \
  actor_rollout_ref.model.path="$MODEL" \
  +actor_rollout_ref.model.override_config.attn_implementation=$ATTN_IMPL \
  actor_rollout_ref.model.use_fused_kernels=$USE_FUSED_KERNELS \
  actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
  ${FSDP_WRAP_CLS:+"+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[$FSDP_WRAP_CLS]"} \
  ${FSDP_WRAP_CLS:+"+actor_rollout_ref.ref.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[$FSDP_WRAP_CLS]"} \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.optim.optimizer_impl=bitsandbytes.optim \
  actor_rollout_ref.actor.optim.optimizer=AdamW8bit \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.entropy_coeff=0.003 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.kl_loss_coef=0.03 \
  actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIM_OFFLOAD:-False} \
  ${PAD_BUCKET:+actor_rollout_ref.actor.fsdp_config.pad_to_length_bucket=$PAD_BUCKET} \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  ${ROLLOUT_LOAD_FORMAT:+actor_rollout_ref.rollout.load_format=$ROLLOUT_LOAD_FORMAT} \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
  actor_rollout_ref.rollout.gpu_memory_utilization=$VLLM_MEM_UTIL \
  actor_rollout_ref.rollout.max_model_len=10240 \
  actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True \
  actor_rollout_ref.rollout.agent.num_workers=8 \
  actor_rollout_ref.rollout.agent.default_agent_loop=$LOOP \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$HERE/configs/agent_loops.yaml" \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256 \
  reward.num_workers=32 \
  reward.reward_manager.source=register \
  reward.reward_manager.name=naive \
  reward.custom_reward_function.path="$HERE/insync_eb/reward.py" \
  reward.custom_reward_function.name=compute_score \
  trainer.v1.sampler.sync_refill_failed_groups=True \
  trainer.n_gpus_per_node=$NGPU \
  trainer.nnodes=1 \
  trainer.total_training_steps=$STEPS \
  trainer.total_epochs=2 \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq=$SAVE_FREQ \
  trainer.resume_mode=auto \
  trainer.default_local_dir="$OUT/ckpts" \
  "trainer.logger=$LOGGER" \
  trainer.project_name=${WANDB_PROJECT:-insync} \
  trainer.experiment_name=$(basename "$OUT") \
  "$@" 2>&1 | tee -a "$OUT/train.log"

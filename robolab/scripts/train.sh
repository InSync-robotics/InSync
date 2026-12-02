#!/usr/bin/env bash
# verl GRPO trainer for the RoboLab planner (pools from scripts/launch_pools.sh). The reported runs over pi0.5:
#   RUN=grpo ARM=grpo LL_POOL_URLS=http://127.0.0.1:18900,... bash train.sh                 (4 GPUs, 40 steps)
#   bash merge_ckpt.sh grpo 40 $WORK_DIR/hf/grpo_s40
#   RUN=insync ARM=insync INIT=$WORK_DIR/hf/grpo_s40 GPUS=0,1,2 TRAIN_BS=33 ROLLOUT_TP=1 VLLM_MEM_UTIL=0.22 \
#     LL_POOL_URLS=... bash train.sh                                                         (3 GPUs, 20 steps)
# Relaunching the same RUN resumes from its latest checkpoint, and must repeat the settings recorded in
# $WORK_DIR/runs/<RUN>/run_settings. Kept checkpoints (ckpts_keep/): every 10th step and step TARGET, so another step
# needs TARGET=<that step> from the RUN's first launch.
# Options: GPUS (0,1,2,3; verl needs TRAIN_BS x 8 divisible by the GPU count), TRAIN_BS (32), ROLLOUT_TP (2),
# VLLM_MEM_UTIL (0.14), TARGET (last step: 40 for grpo, 20 for insync), INSYNC_CREDIT (turn), TASKS, WANDB_MODE.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
[ -z "${INSYNC_ENV:-}" ] || source "$INSYNC_ENV"
: "${RUN:?RUN=<run name>}" "${ARM:?ARM=grpo|insync}" "${LL_POOL_URLS:?LL_POOL_URLS from launch_pools.sh}" "${VERL_PY:?}" "${WORK_DIR:?}"
case "$ARM" in
  grpo)   LAM=0;    INIT=${INIT:-${QWEN_DIR:?}}; TARGET=${TARGET:-40} ;;
  insync) LAM=0.25; : "${INIT:?INIT=<merged GRPO step-40 HF dir>}"; TARGET=${TARGET:-20} ;;
  *) echo "ARM must be grpo or insync"; exit 2 ;;
esac
GPUS=${GPUS:-0,1,2,3}; GPUS=${GPUS// /,}; NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
TASKS=${TASKS:-$R/configs/tasks_train23.txt}
TRAIN_BS=${TRAIN_BS:-32}; ROLLOUT_N=8
# credit over turns (patches/verl/advantage_turn_weight.patch): turn (default) or episode
INSYNC_CREDIT=${INSYNC_CREDIT:-turn}
case "$INSYNC_CREDIT" in episode|turn) ;; *) echo "INSYNC_CREDIT=$INSYNC_CREDIT: use episode or turn"; exit 2 ;; esac
# the trainer venv must carry patches/verl and patches/vllm (a reinstall reverts them): stock verl would train another
# objective without an error (no advantage split over the turns, several optimizer steps per step, no INSYNC_CREDIT)
CHK=$(bash "$R/patches/apply.sh" --check --verl-python "$VERL_PY" 2>&1) || {
  echo "$CHK"; echo "VERL_PY needs verl 0.9.0 and vLLM 0.28.0 with the patches: bash $R/patches/apply.sh --verl-python $VERL_PY"
  exit 2; }
LOG=$WORK_DIR/runs/$RUN; CKPT=$WORK_DIR/ckpt/$RUN; DATA=$WORK_DIR/data/$(basename "$TASKS" .txt)
mkdir -p "$LOG" "$CKPT/ckpts" "$CKPT/ckpts_keep"
[ -f "$DATA/train.parquet" ] || "$VERL_PY" "$R/insync_robolab/build_dataset.py" "$TASKS" "$DATA" 112

# every pool must be listed once and compute THIS arm's reward on THIS task list with groups of ROLLOUT_N; prints their
# executor
EXECUTOR=$("$VERL_PY" - "$LL_POOL_URLS" "$TASKS" "$LAM" "$ROLLOUT_N" <<'PY'
import hashlib, json, sys, urllib.request
urls, tasks_file, lam, n = sys.argv[1].split(","), sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
listed = [u.strip().rstrip("/") for u in urls if u.strip()]
if len(set(listed)) != len(listed):
    sys.exit(f"LL_POOL_URLS lists a pool more than once (pool nodes behind tunnels need a PORT each): {urls}")
tasks = [l.split("\t")[0].strip() for l in open(tasks_file) if l.strip() and not l.startswith("#")]
sha = hashlib.sha1("\n".join(tasks).encode()).hexdigest()
cfgs = [json.load(urllib.request.urlopen(u.rstrip("/") + "/health", timeout=15))["config"] for u in urls]
for u, c in zip(urls, cfgs):
    bad = [k for k, ok in (("lam", abs(c["lam"] - lam) < 1e-9), ("num_envs", c["num_envs"] == n),
                           ("tasks", c["tasks_sha1"] == sha)) if not ok]
    if bad:
        sys.exit(f"pool {u} disagrees with this run on {bad}: {c}")
if any(c != cfgs[0] for c in cfgs):
    sys.exit("pools disagree with each other: " + json.dumps(cfgs))
print("pools ok:", json.dumps(cfgs[0]), file=sys.stderr)
print(cfgs[0]["executor"])
PY
)

# a relaunch resumes the RUN's checkpoint, which does not hold these settings: it must repeat them
SETTINGS="ARM=$ARM EXECUTOR=$EXECUTOR INSYNC_CREDIT=$INSYNC_CREDIT INIT=$INIT TRAIN_BS=$TRAIN_BS TASKS=$TASKS"
if [ -f "$CKPT/ckpts/latest_checkpointed_iteration.txt" ] && [ "$(cat "$LOG/run_settings" 2>/dev/null)" != "$SETTINGS" ]; then
  echo "RUN=$RUN resumes $CKPT/ckpts, trained with: $(cat "$LOG/run_settings" 2>/dev/null || echo '(no record)')"
  echo "this launch has:          $SETTINGS"
  echo "repeat those settings, or start a new RUN"; exit 1
fi
echo "$SETTINGS" > "$LOG/run_settings"

# keep every 10th checkpoint (and the last) out of verl's rolling window, as hard links; the keeper makes one last pass
# after the trainer exits ($$ stays the trainer's pid through the exec below) and stops
( while :; do
    kill -0 $$ 2>/dev/null && gone=0 || gone=1
    latest=$(cat "$CKPT/ckpts/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
    for d in "$CKPT"/ckpts/global_step_*; do
      s=${d##*_}; [ -d "$d/actor" ] && [ "$latest" -ge "$s" ] && { [ $((s % 10)) = 0 ] || [ "$s" = "$TARGET" ]; } || continue
      [ -d "$CKPT/ckpts_keep/global_step_$s" ] || cp -al "$d" "$CKPT/ckpts_keep/global_step_$s"
    done
    [ -d "$CKPT/ckpts_keep/global_step_$TARGET" ] && exit 0; [ $gone = 1 ] && exit 0; sleep 60
  done ) > "$LOG/keeper.log" 2>&1 &

export CUDA_VISIBLE_DEVICES=$GPUS PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" LL_POOL_URLS INSYNC_CREDIT
export INSYNC_LEAVE_FREE_INIT_GB=${INSYNC_LEAVE_FREE_INIT_GB:-20} INSYNC_LEAVE_FREE_GB=${INSYNC_LEAVE_FREE_GB:-10}
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT=1800 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RAY_memory_usage_threshold=0.97 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VERL_FILE_LOGGER_PATH=$LOG/metrics.jsonl WANDB_MODE=${WANDB_MODE:-offline}
cd "$LOG"
exec "$VERL_PY" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=False \
  algorithm.filter_groups.enable=True algorithm.filter_groups.metric=seq_final_reward \
  algorithm.filter_groups.max_inflight_gen_batches=2 \
  '+ray_kwargs.ray_init.object_store_memory=10000000000' \
  data.train_files="$DATA/train.parquet" data.val_files="$DATA/val.parquet" \
  data.train_batch_size=$TRAIN_BS data.max_prompt_length=8192 data.max_response_length=1280 \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path="$INIT" +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.use_fused_kernels=True actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
  actor_rollout_ref.actor.optim.optimizer_impl=bitsandbytes.optim actor_rollout_ref.actor.optim.optimizer=AdamW8bit \
  actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BS actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.entropy_coeff=0.003 actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.03 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP:-2} actor_rollout_ref.rollout.n=$ROLLOUT_N \
  actor_rollout_ref.rollout.gpu_memory_utilization=${VLLM_MEM_UTIL:-0.14} \
  actor_rollout_ref.rollout.max_model_len=10240 actor_rollout_ref.rollout.max_num_seqs=24 \
  '+actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True' \
  actor_rollout_ref.rollout.agent.num_workers=8 actor_rollout_ref.rollout.agent.default_agent_loop=robolab_nextgoal \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$R/configs/agent_loops.yaml" \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  trainer.v1.trainer_mode=colocate_async trainer.v1.colocate_async.num_warmup_batches=1 \
  trainer.v1.sampler.max_off_policy_threshold=2 trainer.v1.sampler.max_off_policy_strategy=wait \
  trainer.v1.sampler.sync_refill_failed_groups=True \
  algorithm.rollout_correction.rollout_is=token algorithm.rollout_correction.rollout_is_threshold=2.0 \
  trainer.n_gpus_per_node=$NGPU trainer.nnodes=1 trainer.total_training_steps=$TARGET trainer.total_epochs=50 \
  trainer.val_before_train=False trainer.resume_mode=auto trainer.max_actor_ckpt_to_keep=2 \
  "trainer.logger=[console,wandb,file]" trainer.project_name=insync-robolab trainer.experiment_name="$RUN" \
  trainer.save_freq=2 trainer.test_freq=-1 trainer.default_local_dir="$CKPT/ckpts" \
  > "$LOG/run.log" 2>&1

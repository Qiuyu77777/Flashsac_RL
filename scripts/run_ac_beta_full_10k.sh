#!/bin/bash
# Quick 10k-step multi-seed check (NOT comparable to 1M finals).
# buffer_min_length lowered to 1000 so learning can start within 10k steps.
# Does not overwrite sched/ 1M runs or sched_beta_screen /.
set -euo pipefail
cd /data/jhy2/FlashSAC
source ~/.bashrc 2>/dev/null || true

export TMPDIR=/data/jhy2/tmp
export TORCHINDUCTOR_CACHE_DIR=/data/jhy2/.torch_cache
export LD_LIBRARY_PATH="${HOME}/.mujoco/mujoco210/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export MKL_SERVICE_FORCE_INTEL=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

STEPS=10000
GROUP=sched_beta_10k
MIN_LEN=1000

run_one() {
  local TAG="$1"
  local SEED="$2"
  local AGE="$3"
  local BETA="$4"
  local NAME="quick_${TAG}_seed${SEED}_steps${STEPS}"
  echo "======== ${NAME} age_weighted=${AGE} beta=${BETA} ========"
  uv run python train.py \
    --overrides group_name=${GROUP} \
    --overrides exp_name=${NAME} \
    --overrides seed=${SEED} \
    --overrides env=mujoco \
    --overrides env.env_name=HalfCheetah-v4 \
    --overrides num_env_steps=${STEPS} \
    --overrides num_train_envs=1 \
    --overrides num_eval_envs=1 \
    --overrides num_record_envs=1 \
    --overrides num_eval_episodes=20 \
    --overrides num_record_episodes=0 \
    --overrides agent=flashSAC \
    --overrides agent.buffer_max_length=1_000_000 \
    --overrides agent.buffer_min_length=${MIN_LEN} \
    --overrides agent.buffer_device_type=cpu \
    --overrides agent.sample_batch_size=512 \
    --overrides agent.use_amp=false \
    --overrides agent.use_compile=false \
    --overrides updates_per_interaction_step=1 \
    --overrides agent.asymmetric_observation=false \
    --overrides gamma=0.99 \
    --overrides n_step=1 \
    --overrides agent.enable_fresh_stale_mixing=true \
    --overrides agent.fresh_data_ratio=0.3 \
    --overrides agent.fresh_data_window=10000 \
    --overrides agent.partition_fallback=fill_from_other \
    --overrides agent.enable_age_weighted_sampling=${AGE} \
    --overrides agent.age_decay_mode=exponential \
    --overrides agent.age_scale=100000 \
    --overrides agent.age_decay_beta=${BETA} \
    --overrides agent.uniform_mix=0.1
  echo "======== done ${NAME} ========"
}

if [[ $# -ge 2 ]]; then
  case "$1" in
    A) run_one A "$2" false 0.0 ;;
    beta075) run_one beta075 "$2" true 0.75 ;;
    beta100) run_one beta100 "$2" true 1.0 ;;
    *) echo "Usage: $0 [A|beta075|beta100] <seed>"; exit 1 ;;
  esac
  exit 0
fi

for SEED in 0 1000 2000; do
  run_one A "$SEED" false 0.0
  run_one beta075 "$SEED" true 0.75
  run_one beta100 "$SEED" true 1.0
done
echo "All 10k jobs finished."

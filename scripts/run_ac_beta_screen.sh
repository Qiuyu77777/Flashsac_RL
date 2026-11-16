#!/bin/bash
# Short-horizon β screen for Fresh–Stale + Age-Weighted Sampling (does NOT overwrite 1M runs).
# Usage:
#   bash scripts/run_ac_beta_screen.sh              # run all: A, β0.75, β1.0, β1.25
#   bash scripts/run_ac_beta_screen.sh beta075      # one job
#   STEPS=200000 bash scripts/run_ac_beta_screen.sh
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

STEPS="${STEPS:-100000}"
GROUP="sched_beta_screen"
SEED=0

run_one() {
  local TAG="$1"
  local AGE="$2"
  local BETA="$3"
  local NAME="screen_${TAG}_steps${STEPS}_seed${SEED}"
  echo "======== ${NAME} age_weighted=${AGE} beta=${BETA} steps=${STEPS} ========"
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
    --overrides num_eval_episodes=50 \
    --overrides num_record_episodes=1 \
    --overrides agent=flashSAC \
    --overrides agent.buffer_max_length=1_000_000 \
    --overrides agent.buffer_min_length=10_000 \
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

case "${1:-all}" in
  all)
    run_one A false 0.0
    run_one beta075 true 0.75
    run_one beta100 true 1.0
    run_one beta125 true 1.25
    ;;
  A) run_one A false 0.0 ;;
  beta075) run_one beta075 true 0.75 ;;
  beta100) run_one beta100 true 1.0 ;;
  beta125) run_one beta125 true 1.25 ;;
  *)
    echo "Usage: $0 [all|A|beta075|beta100|beta125]"; exit 1
    ;;
esac

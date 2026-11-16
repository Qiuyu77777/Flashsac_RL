#!/bin/bash
# 50k screening: base / pred-only / constraint ρ=5e-5 / ρ=2e-5
# New group only — does NOT overwrite sched_latent_screen or sched_latent_mech.
# Usage:
#   bash scripts/run_latent_50k_screen.sh
#   bash scripts/run_latent_50k_screen.sh base
#   bash scripts/run_latent_50k_screen.sh rho5e-5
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

STEPS="${STEPS:-50000}"
GROUP="sched_latent_50k"
SEED=0

common=(
  --overrides group_name=${GROUP}
  --overrides seed=${SEED}
  --overrides env=mujoco
  --overrides env.env_name=HalfCheetah-v4
  --overrides num_env_steps=${STEPS}
  --overrides num_train_envs=1
  --overrides num_eval_envs=1
  --overrides num_record_envs=1
  --overrides num_eval_episodes=50
  --overrides num_record_episodes=1
  --overrides agent=flashSAC
  --overrides agent.buffer_max_length=1_000_000
  --overrides agent.buffer_min_length=10_000
  --overrides agent.buffer_device_type=cpu
  --overrides agent.sample_batch_size=512
  --overrides agent.use_amp=false
  --overrides agent.use_compile=false
  --overrides updates_per_interaction_step=1
  --overrides agent.asymmetric_observation=false
  --overrides gamma=0.99
  --overrides n_step=1
  --overrides agent.enable_fresh_stale_mixing=true
  --overrides agent.fresh_data_ratio=0.3
  --overrides agent.fresh_data_window=10000
  --overrides agent.partition_fallback=fill_from_other
  --overrides agent.enable_age_weighted_sampling=true
  --overrides agent.age_decay_mode=exponential
  --overrides agent.age_scale=100000
  --overrides agent.age_decay_beta=0.2
  --overrides agent.uniform_mix=0.1
  --overrides agent.latent_monitor_size=256
)

run_base() {
  local NAME="s50k_ac_beta02_seed${SEED}"
  echo "======== ${NAME} STEPS=${STEPS} ========"
  uv run python train.py "${common[@]}" \
    --overrides exp_name=${NAME} \
    --overrides agent.enable_latent_predictor=false \
    --overrides agent.enable_latent_constraint=false
}

run_pred() {
  local NAME="s50k_pred_only_seed${SEED}"
  echo "======== ${NAME} STEPS=${STEPS} ========"
  uv run python train.py "${common[@]}" \
    --overrides exp_name=${NAME} \
    --overrides agent.enable_latent_predictor=true \
    --overrides agent.enable_latent_constraint=false
}

run_constraint() {
  local RHO="$1"
  local TAG
  TAG=$(echo "${RHO}" | tr '.' 'p')
  local NAME="s50k_constraint_rho${TAG}_seed${SEED}"
  echo "======== ${NAME} STEPS=${STEPS} rho=${RHO} ========"
  uv run python train.py "${common[@]}" \
    --overrides exp_name=${NAME} \
    --overrides agent.enable_latent_predictor=true \
    --overrides agent.enable_latent_constraint=true \
    --overrides agent.latent_rho_out=${RHO}
}

case "${1:-all}" in
  all)
    run_base
    run_pred
    run_constraint 5e-5
    run_constraint 2e-5
    ;;
  base) run_base ;;
  pred_only) run_pred ;;
  rho5e-5) run_constraint 5e-5 ;;
  rho2e-5) run_constraint 2e-5 ;;
  *)
    echo "Usage: $0 [all|base|pred_only|rho5e-5|rho2e-5]"; exit 1
    ;;
esac

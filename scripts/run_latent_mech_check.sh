#!/bin/bash
# Short mechanism check AFTER diagnosis fixes. Does NOT touch sched_latent_screen/.
# Runs: (1) A+C only (2) predictor-only (3) constraint with ρ=2e-5
# Usage:
#   bash scripts/run_latent_mech_check.sh
#   STEPS=5000 bash scripts/run_latent_mech_check.sh pred_only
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

STEPS="${STEPS:-10000}"
GROUP="sched_latent_mech"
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
  --overrides num_eval_episodes=20
  --overrides num_record_episodes=1
  --overrides agent=flashSAC
  --overrides agent.buffer_max_length=1_000_000
  --overrides agent.buffer_min_length=5_000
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
)

run_base() {
  local NAME="mech_ac_beta02_steps${STEPS}_seed${SEED}"
  echo "======== ${NAME} ========"
  uv run python train.py "${common[@]}" \
    --overrides exp_name=${NAME} \
    --overrides agent.enable_latent_predictor=false \
    --overrides agent.enable_latent_constraint=false
}

run_pred() {
  local NAME="mech_pred_only_steps${STEPS}_seed${SEED}"
  echo "======== ${NAME} ========"
  uv run python train.py "${common[@]}" \
    --overrides exp_name=${NAME} \
    --overrides agent.enable_latent_predictor=true \
    --overrides agent.enable_latent_constraint=false \
    --overrides agent.latent_monitor_size=256
}

run_constraint() {
  local RHO="${1:-2e-5}"
  local TAG
  TAG=$(echo "${RHO}" | tr -d '.')
  local NAME="mech_constraint_rho${TAG}_steps${STEPS}_seed${SEED}"
  echo "======== ${NAME} ========"
  uv run python train.py "${common[@]}" \
    --overrides exp_name=${NAME} \
    --overrides agent.enable_latent_predictor=true \
    --overrides agent.enable_latent_constraint=true \
    --overrides agent.latent_rho_out=${RHO} \
    --overrides agent.latent_monitor_size=256
}

case "${1:-all}" in
  all)
    run_base
    run_pred
    run_constraint 2e-5
    ;;
  base) run_base ;;
  pred_only) run_pred ;;
  constraint) run_constraint "${2:-2e-5}" ;;
  *)
    echo "Usage: $0 [all|base|pred_only|constraint [rho]]"; exit 1
    ;;
esac

#!/bin/bash
# 100k confirmation: Base vs Constraint ρ=5e-5 only.
# Mirrors sched_latent_50k overrides (verified against TB-resolved configs).
# Does NOT overwrite sched_latent_50k / sched_latent_mech / sched_latent_screen.
#
# Phase-1: review this script; do NOT start until explicitly requested.
# Usage (when ready to train):
#   bash scripts/run_latent_100k_confirm.sh              # base then constraint
#   bash scripts/run_latent_100k_confirm.sh base
#   bash scripts/run_latent_100k_confirm.sh constraint
#   bash scripts/run_latent_100k_confirm.sh dry_run       # print resolved diffs only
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
GROUP="sched_latent_100k"
SEED=0
RHO="5e-5"

# Identical to scripts/run_latent_50k_screen.sh common[] except STEPS/GROUP/exp names.
# agent_load_path / buffer_load_path remain null (flashSAC_base.yaml) → no resume from 50k.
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
  local NAME="s100k_ac_beta02_seed${SEED}"
  echo "======== ${NAME} STEPS=${STEPS} GROUP=${GROUP} ========"
  echo "[safety] agent_load_path=null buffer_load_path=null (fresh run)"
  echo "[paths]  runs/${GROUP}/${NAME}/"
  echo "[paths]  models/${GROUP}/${NAME}/HalfCheetah-v4/seed${SEED}-TIMESTAMP/step${STEPS}"
  uv run python train.py "${common[@]}" \
    --overrides exp_name=${NAME} \
    --overrides agent.enable_latent_predictor=false \
    --overrides agent.enable_latent_constraint=false
}

run_constraint() {
  local TAG
  TAG=$(echo "${RHO}" | tr '.' 'p')
  local NAME="s100k_constraint_rho${TAG}_seed${SEED}"
  echo "======== ${NAME} STEPS=${STEPS} rho=${RHO} GROUP=${GROUP} ========"
  echo "[safety] agent_load_path=null buffer_load_path=null (fresh run)"
  echo "[paths]  runs/${GROUP}/${NAME}/"
  echo "[paths]  models/${GROUP}/${NAME}/HalfCheetah-v4/seed${SEED}-TIMESTAMP/step${STEPS}"
  uv run python train.py "${common[@]}" \
    --overrides exp_name=${NAME} \
    --overrides agent.enable_latent_predictor=true \
    --overrides agent.enable_latent_constraint=true \
    --overrides agent.latent_rho_out=${RHO}
}

dry_run() {
  echo "======== dry_run: resolve configs (no training) ========"
  PYTHONPATH=/data/jhy2/FlashSAC uv run python scripts/verify_latent_100k_config.py
}

case "${1:-all}" in
  all)
    run_base
    run_constraint
    ;;
  base) run_base ;;
  constraint) run_constraint ;;
  dry_run) dry_run ;;
  *)
    echo "Usage: $0 [all|base|constraint|dry_run]"; exit 1
    ;;
esac

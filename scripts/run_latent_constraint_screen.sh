#!/bin/bash
# Short-horizon screen: A+C β=0.2 ± latent constraint (ρ_out ablation).
# Does NOT overwrite full 1M runs. Usage:
#   bash scripts/run_latent_constraint_screen.sh           # all: ac_beta02, +latent ρ∈{0.01,0.05,0.2}
#   bash scripts/run_latent_constraint_screen.sh ac_beta02
#   STEPS=50000 bash scripts/run_latent_constraint_screen.sh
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
GROUP="sched_latent_screen"
SEED=0

run_base() {
  local TAG="$1"
  local NAME="screen_${TAG}_steps${STEPS}_seed${SEED}"
  echo "======== ${NAME} (A+C β=0.2, latent OFF) ========"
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
    --overrides agent.enable_age_weighted_sampling=true \
    --overrides agent.age_decay_mode=exponential \
    --overrides agent.age_scale=100000 \
    --overrides agent.age_decay_beta=0.2 \
    --overrides agent.uniform_mix=0.1 \
    --overrides agent.enable_latent_constraint=false
  echo "======== done ${NAME} ========"
}

run_latent() {
  local RHO="$1"
  local TAG="ac_beta02_latent_rho${RHO}"
  local NAME="screen_${TAG}_steps${STEPS}_seed${SEED}"
  echo "======== ${NAME} (A+C β=0.2 + latent ρ_out=${RHO}) ========"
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
    --overrides agent.enable_age_weighted_sampling=true \
    --overrides agent.age_decay_mode=exponential \
    --overrides agent.age_scale=100000 \
    --overrides agent.age_decay_beta=0.2 \
    --overrides agent.uniform_mix=0.1 \
    --overrides agent.enable_latent_constraint=true \
    --overrides agent.latent_rho_out=${RHO} \
    --overrides agent.latent_ema_tau=0.01 \
    --overrides agent.latent_monitor_size=256
  echo "======== done ${NAME} ========"
}

case "${1:-all}" in
  all)
    run_base ac_beta02
    run_latent 0.01
    run_latent 0.05
    run_latent 0.2
    ;;
  ac_beta02) run_base ac_beta02 ;;
  rho001) run_latent 0.01 ;;
  rho005) run_latent 0.05 ;;
  rho02) run_latent 0.2 ;;
  *)
    echo "Usage: $0 [all|ac_beta02|rho001|rho005|rho02]"; exit 1
    ;;
esac

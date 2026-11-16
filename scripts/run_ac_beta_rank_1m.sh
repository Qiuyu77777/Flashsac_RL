#!/bin/bash
# 1M β search in 100k-rank order. Skips β that already have seed0 1M results.
# New runs go to group sched_beta_rank1m (does not overwrite old logs).
set -euo pipefail
cd /data/jhy2/FlashSAC
source ~/.bashrc 2>/dev/null || true

export TMPDIR=/data/jhy2/tmp
export TORCHINDUCTOR_CACHE_DIR=/data/jhy2/.torch_cache
export LD_LIBRARY_PATH="${HOME}/.mujoco/mujoco210/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
export MKL_SERVICE_FORCE_INTEL=0
export CUDA_VISIBLE_DEVICES=0

GROUP=sched_beta_rank1m
SEED=0
STEPS=1000000

# Rank from 100k grid (seed0). Already-finished 1M seed0 are skipped below.
BETAS=(1.40 0.40 0.60 1.20 0.00 0.20 9.00 1.00 6.00 4.00 3.00 2.00 10.00 8.00 7.00 1.80 0.80 5.00 1.60)

run_one() {
  local BETA="$1"
  local TAG
  TAG=$(python3 -c "print('${BETA}'.replace('.','p'))")
  local NAME="rank_beta${TAG}_seed${SEED}"
  if find "models/${GROUP}" -path "*${NAME}*" -type d -name 'step1000000' 2>/dev/null | grep -q .; then
    echo "[skip existing] ${NAME}"
    return 0
  fi
  echo "======== ${NAME} beta=${BETA} steps=${STEPS} ========"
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
    --overrides agent.age_decay_beta=${BETA} \
    --overrides agent.uniform_mix=0.1
  echo "======== done ${NAME} ========"
}

echo "1M rank queue (seed ${SEED}). Reuse existing 1M: beta 0, 0.5, 0.75, 1.0."
for B in "${BETAS[@]}"; do
  case "$B" in
    0.00|1.00)
      echo "[skip reused 1M] beta=${B}"
      continue
      ;;
  esac
  run_one "$B"
done
echo "Rank-1M queue finished."

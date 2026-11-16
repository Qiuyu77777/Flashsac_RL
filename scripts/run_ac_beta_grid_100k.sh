#!/bin/bash
# Coarse β grid (seed0, 100k): 0,0.2,...,2 then 3..10
set -euo pipefail
cd /data/jhy2/FlashSAC
source ~/.bashrc 2>/dev/null || true

export TMPDIR=/data/jhy2/tmp
export TORCHINDUCTOR_CACHE_DIR=/data/jhy2/.torch_cache
export LD_LIBRARY_PATH="${HOME}/.mujoco/mujoco210/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-1}"
export MKL_SERVICE_FORCE_INTEL=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

STEPS="${STEPS:-100000}"
GROUP=sched_beta_grid
SEED=0

mapfile -t BETAS < <(python3 - <<'PY'
betas = [f"{i/10:.2f}" for i in range(0, 21, 2)] + [f"{i:.2f}" for i in range(3, 11)]
print("\n".join(betas))
PY
)

run_one() {
  local BETA="$1"
  local TAG
  TAG=$(python3 -c "print('${BETA}'.replace('.','p'))")
  local NAME="grid_beta${TAG}_steps${STEPS}_seed${SEED}"
  if find "models/${GROUP}" -path "*${NAME}*" -type d -name "step${STEPS}" 2>/dev/null | grep -q .; then
    echo "[skip] ${NAME}"
    return 0
  fi
  echo "======== ${NAME} beta=${BETA} ========"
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

echo "Beta grid (${#BETAS[@]} jobs, GPU=${CUDA_VISIBLE_DEVICES}): ${BETAS[*]}"
for B in "${BETAS[@]}"; do
  run_one "$B"
done
echo "Beta grid finished."

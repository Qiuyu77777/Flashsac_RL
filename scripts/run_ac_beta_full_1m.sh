#!/bin/bash
# Formal 1M validation: A vs A+C β∈{0.75,1.0}, seeds 0/1000/2000.
# Does NOT overwrite old sched/fresh_stale or sched/ac_E* runs.
#
# Reuse (skip) already-finished seed0:
#   A      → runs/sched/fresh_stale   (~15111)
#   β=1.0  → runs/sched/ac_E4_beta1  (~15198)
#
# Usage:
#   bash scripts/run_ac_beta_full_1m.sh           # all missing jobs
#   bash scripts/run_ac_beta_full_1m.sh beta075 0
#   bash scripts/run_ac_beta_full_1m.sh A 1000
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

STEPS=1000000
GROUP=sched_beta_full

run_one() {
  local TAG="$1"   # A | beta075 | beta100
  local SEED="$2"
  local AGE="$3"
  local BETA="$4"
  local NAME="full_${TAG}_seed${SEED}"

  # Skip if this exact exp dir already has a finished 1M checkpoint marker under models
  if [[ -d "models/${GROUP}/${NAME}" ]] || ls -d "runs/${GROUP}/${NAME}"/*/ 2>/dev/null | grep -q .; then
    # still allow re-run only if forced
    if [[ "${FORCE:-0}" != "1" ]] && find "models/${GROUP}" -path "*${NAME}*" -type d -name 'step1000000' 2>/dev/null | grep -q .; then
      echo "[skip] ${NAME} already has step1000000"
      return 0
    fi
  fi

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

if [[ $# -ge 2 ]]; then
  case "$1" in
    A) run_one A "$2" false 0.0 ;;
    beta075) run_one beta075 "$2" true 0.75 ;;
    beta100) run_one beta100 "$2" true 1.0 ;;
    *) echo "Usage: $0 [A|beta075|beta100] <seed>"; exit 1 ;;
  esac
  exit 0
fi

echo "Plan: reuse A@seed0 and beta100@seed0 from prior sched/ runs; run 7 missing 1M jobs."
# β=0.75 all seeds
run_one beta075 0 true 0.75
run_one beta075 1000 true 0.75
run_one beta075 2000 true 0.75
# A remaining seeds
run_one A 1000 false 0.0
run_one A 2000 false 0.0
# β=1.0 remaining seeds
run_one beta100 1000 true 1.0
run_one beta100 2000 true 1.0

echo "All queued jobs finished."

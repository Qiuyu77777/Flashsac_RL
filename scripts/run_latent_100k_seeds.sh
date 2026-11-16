#!/bin/bash
# Multi-seed 100k confirmation: seeds {0,1,2} × {Base, Constraint ρ=5e-5}.
# Group: sched_latent_100k_seeds — does NOT overwrite sched_latent_50k / sched_latent_100k.
#
# Phase-1: review + dry_run only. Do NOT train until explicitly requested.
#
# Seed0 reuse policy (see docs/latent_100k_seeds_plan.md):
#   Default RERUN_SEED0=1 — re-run seed0 in this group (code version of prior
#   sched_latent_100k seed0 is not embedded in logs; tree is dirty; duplicate
#   timestamps exist → cannot certify bit-identical code → prefer re-run).
#   Set RERUN_SEED0=0 to skip seed0 training and only run seeds 1–2; summary
#   tools can still pull the *later* sched_latent_100k seed0 runs as reference
#   (documented risk).
#
# Usage (when ready):
#   bash scripts/run_latent_100k_seeds.sh dry_run
#   bash scripts/run_latent_100k_seeds.sh              # all 6 (or 4 if RERUN_SEED0=0)
#   bash scripts/run_latent_100k_seeds.sh seed1
#   SEEDS="1 2" bash scripts/run_latent_100k_seeds.sh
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
GROUP="sched_latent_100k_seeds"
RHO="5e-5"
RERUN_SEED0="${RERUN_SEED0:-1}"

# Same overrides as sched_latent_100k / sched_latent_50k (verified against TB).
# agent_load_path / buffer_load_path stay null → no checkpoint resume.
common_for_seed() {
  local SEED="$1"
  cat <<EOF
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
EOF
}

write_run_meta() {
  local OUTDIR="$1"
  mkdir -p "${OUTDIR}"
  {
    echo "group=${GROUP}"
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "hostname=$(hostname)"
    echo "pwd=$(pwd)"
    echo "git_head=$(git rev-parse HEAD 2>/dev/null || echo NA)"
    echo "git_dirty=$(git status --porcelain 2>/dev/null | wc -l)"
    echo "python=$(uv run python -c 'import sys; print(sys.version.split()[0])' 2>/dev/null || echo NA)"
    echo "torch=$(uv run python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo NA)"
    echo "numpy=$(uv run python -c 'import numpy; print(numpy.__version__)' 2>/dev/null || echo NA)"
    echo "cuda_visible=${CUDA_VISIBLE_DEVICES}"
  } > "${OUTDIR}/run_meta.txt"
}

run_base() {
  local SEED="$1"
  local NAME="s100k_seeds_base_seed${SEED}"
  local META_DIR="runs/${GROUP}/${NAME}/_launch_meta"
  echo "======== ${NAME} STEPS=${STEPS} ========"
  echo "[safety] agent_load_path=null buffer_load_path=null"
  echo "[paths]  runs/${GROUP}/${NAME}/"
  echo "[paths]  models/${GROUP}/${NAME}/HalfCheetah-v4/seed${SEED}-TIMESTAMP/step${STEPS}"
  write_run_meta "${META_DIR}"
  # shellcheck disable=SC2046
  uv run python train.py $(common_for_seed "${SEED}") \
    --overrides exp_name="${NAME}" \
    --overrides agent.enable_latent_predictor=false \
    --overrides agent.enable_latent_constraint=false
}

run_constraint() {
  local SEED="$1"
  local TAG
  TAG=$(echo "${RHO}" | tr '.' 'p')
  local NAME="s100k_seeds_constraint_rho${TAG}_seed${SEED}"
  local META_DIR="runs/${GROUP}/${NAME}/_launch_meta"
  echo "======== ${NAME} STEPS=${STEPS} rho=${RHO} ========"
  echo "[safety] agent_load_path=null buffer_load_path=null"
  echo "[paths]  runs/${GROUP}/${NAME}/"
  echo "[paths]  models/${GROUP}/${NAME}/HalfCheetah-v4/seed${SEED}-TIMESTAMP/step${STEPS}"
  write_run_meta "${META_DIR}"
  # shellcheck disable=SC2046
  uv run python train.py $(common_for_seed "${SEED}") \
    --overrides exp_name="${NAME}" \
    --overrides agent.enable_latent_predictor=true \
    --overrides agent.enable_latent_constraint=true \
    --overrides agent.latent_rho_out="${RHO}"
}

run_pair() {
  local SEED="$1"
  run_base "${SEED}"
  run_constraint "${SEED}"
}

default_seeds() {
  if [[ "${RERUN_SEED0}" == "1" ]]; then
    echo "0 1 2"
  else
    echo "1 2"
  fi
}

dry_run() {
  echo "======== dry_run (no training) ========"
  echo "RERUN_SEED0=${RERUN_SEED0} → seeds to train: $(default_seeds)"
  PYTHONPATH=/data/jhy2/FlashSAC uv run python scripts/verify_latent_100k_seeds_config.py
}

case "${1:-all}" in
  dry_run) dry_run ;;
  all)
    for s in $(default_seeds); do
      run_pair "${s}"
    done
    ;;
  seed0) run_pair 0 ;;
  seed1) run_pair 1 ;;
  seed2) run_pair 2 ;;
  base)
    # Usage: bash ... base <seed>
    run_base "${2:?seed required}"
    ;;
  constraint)
    run_constraint "${2:?seed required}"
    ;;
  *)
    echo "Usage: $0 [dry_run|all|seed0|seed1|seed2|base <seed>|constraint <seed>]"
    echo "  RERUN_SEED0=1 (default) includes seed0; RERUN_SEED0=0 skips seed0 training"
    exit 1
    ;;
esac

#!/bin/bash
# Fair multi-seed A+C vs original FlashSAC (100k, HalfCheetah-v4).
# Group: sched_ac_seeds_100k — does NOT overwrite sched_latent_* or sched_beta_*.
#
# Arms:
#   baseline  — A off, C off, latent off  (original uniform replay)
#   a_only    — A on,  C off, latent off  (optional ablation; default ON)
#   ac        — A on,  C on β=0.2, latent off
#
# Phase-1: dry_run only until you confirm training.
# Usage:
#   bash scripts/run_ac_seeds_100k.sh dry_run
#   bash scripts/run_ac_seeds_100k.sh              # all seeds × arms
#   INCLUDE_A_ONLY=0 bash scripts/run_ac_seeds_100k.sh
#   bash scripts/run_ac_seeds_100k.sh seed1
#   bash scripts/run_ac_seeds_100k.sh baseline 0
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
GROUP="sched_ac_seeds_100k"
INCLUDE_A_ONLY="${INCLUDE_A_ONLY:-1}"

# Shared with latent 100k seeds protocol (eval/buffer/AMP) for fair comparison to those runs.
# Explicitly disable latent; A/C set per arm (YAML defaults currently have A+C on).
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
--overrides agent.enable_latent_predictor=false
--overrides agent.enable_latent_constraint=false
--overrides agent.fresh_data_ratio=0.3
--overrides agent.fresh_data_window=10000
--overrides agent.partition_fallback=fill_from_other
--overrides agent.age_decay_mode=exponential
--overrides agent.age_scale=100000
--overrides agent.age_decay_beta=0.2
--overrides agent.uniform_mix=0.1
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
    echo "include_a_only=${INCLUDE_A_ONLY}"
  } > "${OUTDIR}/run_meta.txt"
}

run_baseline() {
  local SEED="$1"
  local NAME="ac100k_baseline_seed${SEED}"
  echo "======== ${NAME} (A=off C=off latent=off) ========"
  write_run_meta "runs/${GROUP}/${NAME}/_launch_meta"
  # shellcheck disable=SC2046
  uv run python train.py $(common_for_seed "${SEED}") \
    --overrides exp_name="${NAME}" \
    --overrides agent.enable_fresh_stale_mixing=false \
    --overrides agent.enable_age_weighted_sampling=false
}

run_a_only() {
  local SEED="$1"
  local NAME="ac100k_a_only_seed${SEED}"
  echo "======== ${NAME} (A=on C=off latent=off) ========"
  write_run_meta "runs/${GROUP}/${NAME}/_launch_meta"
  # shellcheck disable=SC2046
  uv run python train.py $(common_for_seed "${SEED}") \
    --overrides exp_name="${NAME}" \
    --overrides agent.enable_fresh_stale_mixing=true \
    --overrides agent.enable_age_weighted_sampling=false
}

run_ac() {
  local SEED="$1"
  local NAME="ac100k_ac_beta02_seed${SEED}"
  echo "======== ${NAME} (A=on C=on β=0.2 latent=off) ========"
  write_run_meta "runs/${GROUP}/${NAME}/_launch_meta"
  # shellcheck disable=SC2046
  uv run python train.py $(common_for_seed "${SEED}") \
    --overrides exp_name="${NAME}" \
    --overrides agent.enable_fresh_stale_mixing=true \
    --overrides agent.enable_age_weighted_sampling=true \
    --overrides agent.age_decay_beta=0.2
}

run_seed_all_arms() {
  local SEED="$1"
  run_baseline "${SEED}"
  if [[ "${INCLUDE_A_ONLY}" == "1" ]]; then
    run_a_only "${SEED}"
  fi
  run_ac "${SEED}"
}

dry_run() {
  echo "======== dry_run (no training) ========"
  echo "INCLUDE_A_ONLY=${INCLUDE_A_ONLY} STEPS=${STEPS} GROUP=${GROUP}"
  PYTHONPATH=/data/jhy2/FlashSAC uv run python scripts/verify_ac_seeds_100k_config.py
}

case "${1:-all}" in
  dry_run) dry_run ;;
  all)
    for s in 0 1 2; do
      run_seed_all_arms "${s}"
    done
    ;;
  seed0) run_seed_all_arms 0 ;;
  seed1) run_seed_all_arms 1 ;;
  seed2) run_seed_all_arms 2 ;;
  baseline) run_baseline "${2:?seed required}" ;;
  a_only) run_a_only "${2:?seed required}" ;;
  ac) run_ac "${2:?seed required}" ;;
  *)
    echo "Usage: $0 [dry_run|all|seed0|seed1|seed2|baseline <seed>|a_only <seed>|ac <seed>]"
    echo "  INCLUDE_A_ONLY=0 to skip A-only ablation (default 1)"
    exit 1
    ;;
esac

#!/bin/bash
# Fresh–Stale Mixing (+ optional Age-Weighted Sampling) on HalfCheetah-v4.
# Usage:
#   bash scripts/run_fresh_stale_age_weighted.sh              # A+C β=0.2 (default best seed0)
#   bash scripts/run_fresh_stale_age_weighted.sh fresh_stale  # A only
#   bash scripts/run_fresh_stale_age_weighted.sh age_weighted # same as default (β=0.2)
set -euo pipefail
cd /data/jhy2/FlashSAC
source ~/.bashrc 2>/dev/null || true

export TMPDIR=/data/jhy2/tmp
export TORCHINDUCTOR_CACHE_DIR=/data/jhy2/.torch_cache
export LD_LIBRARY_PATH="${HOME}/.mujoco/mujoco210/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
export MKL_SERVICE_FORCE_INTEL=0

MODE="${1:-age_weighted}"
case "$MODE" in
  fresh_stale|A|a)
    AGE=false; BETA=0.0; NAME=fresh_stale_mix
    ;;
  age_weighted|AC|ac|A+C|beta02)
    AGE=true; BETA=0.2; NAME=fresh_stale_age_weighted_beta02
    ;;
  *)
    echo "Usage: $0 [fresh_stale|age_weighted]"; exit 1
    ;;
esac

echo "Running method=$MODE -> group=fresh_stale_age_weighted exp=$NAME age_weighted=$AGE beta=$BETA"

exec uv run python train.py \
  --overrides group_name=fresh_stale_age_weighted \
  --overrides exp_name=${NAME} \
  --overrides seed=0 \
  --overrides env=mujoco \
  --overrides env.env_name=HalfCheetah-v4 \
  --overrides num_env_steps=1_000_000 \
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

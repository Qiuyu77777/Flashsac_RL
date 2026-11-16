#!/usr/bin/env bash
# Formal A+C + Latent balls (Small / Large / Combined), HalfCheetah-v4, seed0, 1M.
# Protocol matches scripts/ac_fixed_3seed_scheduler.py (formal matrix).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ARM="${1:?arm: small|large|combined|diag_rel}"
SEED="${2:-0}"
STEPS="${3:-1000000}"
GROUP="${GROUP_NAME:-sched_ac_latent_balls_1m}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"

common=(
  --overrides group_name="$GROUP"
  --overrides seed="$SEED"
  --overrides env=mujoco
  --overrides env.env_name=HalfCheetah-v4
  --overrides "num_env_steps=$STEPS"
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
  --overrides agent.age_decay_enable_after_env_steps=0
  --overrides agent.age_decay_warmup_env_steps=0
  --overrides agent_load_path=null
  --overrides buffer_load_path=null
)

case "$ARM" in
  small)
    EXP="ac_small_rho1e-5_seed${SEED}"
    extra=(
      --overrides exp_name="$EXP"
      --overrides agent.enable_latent_constraint=true
      --overrides agent.enable_latent_param_constraint=false
      --overrides agent.latent_rho_out=1.0e-5
    )
    ;;
  large)
    EXP="ac_large_rho5e-5_seed${SEED}"
    extra=(
      --overrides exp_name="$EXP"
      --overrides agent.enable_latent_constraint=true
      --overrides agent.enable_latent_param_constraint=false
      --overrides agent.latent_rho_out=5.0e-5
    )
    ;;
  combined)
    # rho_param must be set via LATENT_RHO_PARAM after short diagnostic.
    RHO_PARAM="${LATENT_RHO_PARAM:?set LATENT_RHO_PARAM from short diagnostic}"
    EXP="ac_combined_rho5e-5_param${RHO_PARAM}_seed${SEED}"
    # sanitize exp name
    EXP="$(echo "$EXP" | tr './' '__')"
    extra=(
      --overrides exp_name="$EXP"
      --overrides agent.enable_latent_constraint=true
      --overrides agent.enable_latent_param_constraint=true
      --overrides agent.latent_rho_out=5.0e-5
      --overrides "agent.latent_rho_param=$RHO_PARAM"
    )
    ;;
  diag_rel)
    # Short A+C + Large error-ball only; log param_rel_norm to calibrate rho_param.
    EXP="diag_rel_rho5e-5_seed${SEED}"
    GROUP="${GROUP_NAME:-sched_ac_latent_balls_diag}"
    extra=(
      --overrides group_name="$GROUP"
      --overrides exp_name="$EXP"
      --overrides agent.enable_latent_constraint=true
      --overrides agent.enable_latent_param_constraint=false
      --overrides agent.latent_rho_out=5.0e-5
    )
    ;;
  *)
    echo "unknown arm: $ARM" >&2
    exit 2
    ;;
esac

META_DIR="runs/$GROUP/$EXP/_launch_meta"
mkdir -p "$META_DIR"
{
  echo "arm=$ARM"
  echo "seed=$SEED"
  echo "steps=$STEPS"
  echo "group=$GROUP"
  echo "exp=$EXP"
  echo "gpu=$GPU"
  echo "git_head=$(git rev-parse HEAD 2>/dev/null || echo NA)"
  echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "LATENT_RHO_PARAM=${LATENT_RHO_PARAM:-}"
  echo "cmd=CUDA_VISIBLE_DEVICES=$GPU uv run python train.py ${common[*]} ${extra[*]}"
} | tee "$META_DIR/run_meta.txt"

export CUDA_VISIBLE_DEVICES="$GPU"
set +e
uv run python train.py "${common[@]}" "${extra[@]}" 2>&1 | tee "$META_DIR/train.log"
EC=${PIPESTATUS[0]}
set -e
{
  echo "ended_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "exit_code=$EC"
} >> "$META_DIR/run_meta.txt"
exit "$EC"

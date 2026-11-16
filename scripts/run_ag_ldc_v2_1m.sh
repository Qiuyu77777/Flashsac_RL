#!/usr/bin/env bash
# AG-LDC v2 formal 1M arms on formal A+C base.
# Does NOT overwrite A+C, AG-LDC v1, or old LC runs.
# Usage: bash scripts/run_ag_ldc_v2_1m.sh small|large_l1|combined|latent_ablation [seed] [steps]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ARM="${1:?arm: small|large_l1|combined|latent_ablation}"
SEED="${2:-0}"
STEPS="${3:-1000000}"
GROUP="${GROUP_NAME:-sched_ag_ldc_v2_1m}"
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
  --overrides agent.enable_latent_predictor=false
  --overrides agent.enable_latent_constraint=false
  --overrides agent.enable_latent_param_constraint=false
  --overrides agent.enable_ag_ldc_large=false
  --overrides agent.enable_ag_ldc_small=false
  --overrides agent.enable_ag_ldc_support=false
  --overrides agent_load_path=null
  --overrides buffer_load_path=null
  --overrides "save_checkpoint_per_interaction_step=100000"
  --overrides "save_buffer_per_interaction_step=100000"
)

case "$ARM" in
  small)
    EXP="v2_small_gated_awr_seed${SEED}"
    extra=(
      --overrides exp_name="$EXP"
      --overrides agent.enable_ag_ldc_v2_small=true
      --overrides agent.enable_ag_ldc_v2_large_l1=false
      --overrides agent.enable_ag_ldc_v2_combined=false
      --overrides agent.enable_ag_ldc_v2_latent_ablation=false
    )
    ;;
  large_l1)
    EXP="v2_large_support_tight_seed${SEED}"
    extra=(
      --overrides exp_name="$EXP"
      --overrides agent.enable_ag_ldc_v2_small=false
      --overrides agent.enable_ag_ldc_v2_large_l1=true
      --overrides agent.enable_ag_ldc_v2_combined=false
      --overrides agent.enable_ag_ldc_v2_latent_ablation=false
    )
    ;;
  combined)
    EXP="v2_combined_gated_seed${SEED}"
    extra=(
      --overrides exp_name="$EXP"
      --overrides agent.enable_ag_ldc_v2_small=false
      --overrides agent.enable_ag_ldc_v2_large_l1=false
      --overrides agent.enable_ag_ldc_v2_combined=true
      --overrides agent.enable_ag_ldc_v2_latent_ablation=false
      --overrides agent.ag_ldc_v2_large_independent_of_gate=false
    )
    ;;
  latent_ablation)
    EXP="v2_small_mag_latent_seed${SEED}"
    extra=(
      --overrides exp_name="$EXP"
      --overrides agent.enable_ag_ldc_v2_small=false
      --overrides agent.enable_ag_ldc_v2_large_l1=false
      --overrides agent.enable_ag_ldc_v2_combined=false
      --overrides agent.enable_ag_ldc_v2_latent_ablation=true
    )
    ;;
  *)
    echo "Unknown arm: $ARM" >&2
    exit 2
    ;;
esac

META_DIR="runs/$GROUP/$EXP/_launch_meta"
if [[ -f "$META_DIR/run_meta.txt" ]] && grep -q '^exit_code=0$' "$META_DIR/run_meta.txt" 2>/dev/null; then
  echo "Refusing to overwrite completed run: runs/$GROUP/$EXP" >&2
  exit 3
fi
if [[ -d "runs/$GROUP/$EXP" ]]; then
  if [[ ! -f "$META_DIR/run_meta.txt" ]] || ! grep -q '^exit_code=0$' "$META_DIR/run_meta.txt" 2>/dev/null; then
    TS="$(date -u +%Y%m%dT%H%M%SZ)"
    mv "runs/$GROUP/$EXP" "runs/$GROUP/${EXP}_incomplete_${TS}"
  fi
fi

mkdir -p "$META_DIR"
CFG_SNAP="$META_DIR/config_snapshot.txt"
{
  echo "arm=$ARM"
  echo "seed=$SEED"
  echo "steps=$STEPS"
  echo "group=$GROUP"
  echo "exp=$EXP"
  echo "gpu=$GPU"
  echo "git_head=$(git rev-parse HEAD 2>/dev/null || echo NA)"
  echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "formal_ac_ref_return=15323.5"
  echo "cmd=CUDA_VISIBLE_DEVICES=$GPU uv run python train.py ${common[*]} ${extra[*]}"
} | tee "$META_DIR/run_meta.txt"
printf '%s\n' "${common[@]}" "${extra[@]}" > "$CFG_SNAP"

echo "[AG-LDC v2] arm=$ARM exp=$EXP group=$GROUP seed=$SEED steps=$STEPS gpu=$GPU"
export CUDA_VISIBLE_DEVICES="$GPU"
set +e
uv run python train.py "${common[@]}" "${extra[@]}" 2>&1 | tee "$META_DIR/train.log"
EC=${PIPESTATUS[0]}
set -e
{
  echo "ended_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "exit_code=$EC"
} | tee -a "$META_DIR/run_meta.txt"
exit "$EC"

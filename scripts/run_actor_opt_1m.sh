#!/usr/bin/env bash
# Single Actor-opt 1M arm on A+C base. Used by the serial pipeline.
# Usage: bash scripts/run_actor_opt_1m.sh <method> [seed] [steps]
# methods: none|agc|ass|kl|natr|kl_adaptive|kl_backtrack|kl_robust|kl_hybrid
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

METHOD="${1:?method}"
SEED="${2:-0}"
STEPS="${3:-1000000}"
GROUP="${GROUP_NAME:-sched_actor_opt_1m}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
EXP="actor_opt_${METHOD}_seed${SEED}"

case "$METHOD" in
  none|agc|ass|kl|natr|kl_adaptive|kl_backtrack|kl_robust|kl_hybrid) ;;
  *) echo "Unknown method=$METHOD" >&2; exit 2 ;;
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

common=(
  --overrides group_name="$GROUP"
  --overrides exp_name="$EXP"
  --overrides seed="$SEED"
  --overrides env=mujoco
  --overrides env.env_name=HalfCheetah-v4
  --overrides "num_env_steps=$STEPS"
  --overrides num_train_envs=1
  --overrides num_eval_envs=1
  --overrides num_record_envs=1
  --overrides num_eval_episodes=50
  --overrides agent=flashSAC
  --overrides agent.buffer_max_length=1_000_000
  --overrides agent.buffer_min_length=10_000
  --overrides agent.buffer_device_type=cpu
  --overrides agent.sample_batch_size=512
  --overrides agent.use_amp=false
  --overrides agent.use_compile=false
  --overrides updates_per_interaction_step=1
  --overrides agent.enable_fresh_stale_mixing=true
  --overrides agent.fresh_data_ratio=0.3
  --overrides agent.fresh_data_window=10000
  --overrides agent.enable_age_weighted_sampling=true
  --overrides agent.age_decay_mode=exponential
  --overrides agent.age_scale=100000
  --overrides agent.age_decay_beta=0.2
  --overrides agent.uniform_mix=0.1
  --overrides agent.actor_opt_method="$METHOD"
  --overrides agent_load_path=null
  --overrides buffer_load_path=null
  --overrides "save_checkpoint_per_interaction_step=100000"
  --overrides "save_buffer_per_interaction_step=100000"
)

{
  echo "method=$METHOD"
  echo "seed=$SEED"
  echo "group=$GROUP"
  echo "exp=$EXP"
  echo "gpu=$GPU"
  echo "git_head=$(git rev-parse HEAD 2>/dev/null || echo NA)"
  echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "formal_ac_ref_return=15323.5"
  echo "steps=$STEPS"
} | tee "$META_DIR/run_meta.txt"
printf '%s\n' "${common[@]}" > "$META_DIR/config_snapshot.txt"

echo "[actor_opt] method=$METHOD exp=$EXP group=$GROUP gpu=$GPU steps=$STEPS"
export CUDA_VISIBLE_DEVICES="$GPU"
set +e
uv run python train.py "${common[@]}" 2>&1 | tee "$META_DIR/train.log"
EC=${PIPESTATUS[0]}
set -e
{
  echo "ended_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "exit_code=$EC"
} | tee -a "$META_DIR/run_meta.txt"

# Basic post-checks for pipeline
if [[ "$EC" -eq 0 ]]; then
  if ! find "runs/$GROUP/$EXP" -name 'events.out.tfevents*' | grep -q .; then
    echo "ERROR: train exit 0 but no tensorboard events under runs/$GROUP/$EXP" >&2
    echo "exit_code=4" >> "$META_DIR/run_meta.txt"
    exit 4
  fi
  if grep -Eiq 'nan|inf' "$META_DIR/train.log" && grep -Eiq 'loss.*(nan|inf)|(nan|inf).*loss' "$META_DIR/train.log"; then
    echo "ERROR: NaN/Inf loss signatures in train.log" >&2
    echo "exit_code=5" >> "$META_DIR/run_meta.txt"
    exit 5
  fi
fi
exit "$EC"

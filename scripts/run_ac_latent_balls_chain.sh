#!/usr/bin/env bash
# Sequential Small → Large → Combined 1M. Never overwrites completed runs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

GROUP="${GROUP_NAME:-sched_ac_latent_balls_1m}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"
SEED="${SEED:-0}"
STEPS="${STEPS:-1000000}"
# Calibrated: see runs/sched_ac_latent_balls_diag/rho_param_calibration.json
export LATENT_RHO_PARAM="${LATENT_RHO_PARAM:-1.0e-3}"
export GROUP_NAME="$GROUP"
export CUDA_VISIBLE_DEVICES="$GPU"

LOGDIR="runs/$GROUP/_chain"
mkdir -p "$LOGDIR"
CHAIN_LOG="$LOGDIR/chain.log"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$CHAIN_LOG"; }

run_arm() {
  local arm="$1"
  local exp
  case "$arm" in
    small) exp="ac_small_rho1e-5_seed${SEED}" ;;
    large) exp="ac_large_rho5e-5_seed${SEED}" ;;
    combined)
      local rp
      rp="$(echo "$LATENT_RHO_PARAM" | tr './' '__')"
      exp="ac_combined_rho5e-5_param${rp}_seed${SEED}"
      ;;
    *) echo "bad arm $arm"; exit 2 ;;
  esac
  local meta="runs/$GROUP/$exp/_launch_meta/run_meta.txt"
  if [[ -f "$meta" ]] && rg -q '^exit_code=0$' "$meta" 2>/dev/null; then
    if [[ -d "models/$GROUP/$exp" ]] && find "models/$GROUP/$exp" -path '*step1000000*' -type d 2>/dev/null | head -1 | grep -q .; then
      log "SKIP $arm ($exp) already complete exit_code=0 with step1000000"
      return 0
    fi
  fi
  log "START arm=$arm exp=$exp gpu=$GPU rho_param=$LATENT_RHO_PARAM"
  set +e
  bash scripts/run_ac_latent_balls_1m.sh "$arm" "$SEED" "$STEPS" >"$LOGDIR/launcher_${arm}.log" 2>&1
  local ec=$?
  set -e
  log "END arm=$arm exit_code=$ec"
  if [[ "$ec" -ne 0 ]]; then
    log "ABORT chain after $arm failure"
    exit "$ec"
  fi
  # Verify 1M checkpoint exists
  if ! find "models/$GROUP/$exp" -path '*step1000000*' -type d 2>/dev/null | head -1 | grep -q .; then
    log "ABORT: $arm finished but no step1000000 checkpoint"
    exit 1
  fi
}

log "chain begin git=$(git rev-parse HEAD) gpu=$GPU steps=$STEPS LATENT_RHO_PARAM=$LATENT_RHO_PARAM"
# GPU probe (do not kill foreign procs)
nvidia-smi --query-gpu=index,name,memory.free,memory.used,utilization.gpu --format=csv | tee -a "$CHAIN_LOG"
run_arm small
run_arm large
run_arm combined
log "chain COMPLETE all three arms"
exit 0

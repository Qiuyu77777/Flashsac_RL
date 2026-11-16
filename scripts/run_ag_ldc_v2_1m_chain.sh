#!/usr/bin/env bash
# Sequential AG-LDC v2 1M: Small -> Large L1 -> Combined on one GPU.
# Group: sched_ag_ldc_v2_1m (does not touch v1 / A+C / old LC).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
GROUP="${GROUP_NAME:-sched_ag_ldc_v2_1m}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"
SEED="${1:-0}"
LOG="runs/$GROUP/_chain/chain.log"
mkdir -p "runs/$GROUP/_chain"
log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

export CUDA_VISIBLE_DEVICES="$GPU"
export GROUP_NAME="$GROUP"

log "START AG-LDC v2 chain seed=$SEED gpu=$GPU git=$(git rev-parse HEAD 2>/dev/null || echo NA)"
for ARM in small large_l1 combined; do
  log "START $ARM"
  set +e
  bash scripts/run_ag_ldc_v2_1m.sh "$ARM" "$SEED" 1000000
  EC=$?
  set -e
  log "END $ARM exit_code=$EC"
  if [[ "$EC" -ne 0 ]]; then
    log "ABORT chain at $ARM"
    exit "$EC"
  fi
done
log "ALL THREE ARMS COMPLETE"
log "DONE"

#!/usr/bin/env bash
# Sequential AG-LDC 1M: Large -> Small -> Combined on one GPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
GROUP="${GROUP_NAME:-sched_ag_ldc_1m}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"
SEED="${1:-0}"
LOG="runs/$GROUP/_chain/chain.log"
mkdir -p "runs/$GROUP/_chain"
log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

export CUDA_VISIBLE_DEVICES="$GPU"
export GROUP_NAME="$GROUP"

log "START AG-LDC chain seed=$SEED gpu=$GPU git=$(git rev-parse HEAD)"
for ARM in large small combined; do
  log "START $ARM"
  set +e
  bash scripts/run_ag_ldc_1m.sh "$ARM" "$SEED" 1000000
  EC=$?
  set -e
  log "END $ARM exit_code=$EC"
  if [[ "$EC" -ne 0 ]]; then
    log "ABORT chain at $ARM"
    exit "$EC"
  fi
done
log "ALL THREE ARMS COMPLETE"
uv run python scripts/summarize_ag_ldc.py | tee -a "$LOG" || true
log "DONE"

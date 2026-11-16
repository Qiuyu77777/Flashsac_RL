#!/usr/bin/env bash
# Wait for in-flight Small 1M, then run Large + Combined.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
GROUP=sched_ac_latent_balls_1m
export GROUP_NAME="$GROUP"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export LATENT_RHO_PARAM="${LATENT_RHO_PARAM:-1.0e-3}"
LOG="runs/$GROUP/_chain/continue.log"
mkdir -p "runs/$GROUP/_chain"
log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOG"; }

SMALL_META="runs/$GROUP/ac_small_rho1e-5_seed0/_launch_meta/run_meta.txt"
# Wait until small launcher exits and meta has exit_code
log "waiting for Small pid/meta..."
while true; do
  if [[ -f "$SMALL_META" ]] && rg -q '^exit_code=' "$SMALL_META"; then
    break
  fi
  # also stop waiting if no train process and meta has exit
  if ! pgrep -f 'exp_name=ac_small_rho1e-5_seed0' >/dev/null 2>&1; then
    sleep 5
    if [[ -f "$SMALL_META" ]] && rg -q '^exit_code=' "$SMALL_META"; then
      break
    fi
    # still no exit_code — maybe crashed without writing; check train log age
    if ! pgrep -f 'run_ac_latent_balls_1m.sh small' >/dev/null 2>&1; then
      log "Small processes gone but no exit_code yet; sleeping 30s"
      sleep 30
      if [[ -f "$SMALL_META" ]] && rg -q '^exit_code=' "$SMALL_META"; then
        break
      fi
      log "ABORT: Small ended without exit_code"
      exit 1
    fi
  fi
  sleep 60
done
ec=$(rg -n '^exit_code=' "$SMALL_META" | tail -1 | cut -d= -f2)
log "Small exit_code=$ec"
if [[ "$ec" != "0" ]]; then
  log "ABORT chain: Small failed"
  exit 1
fi
if ! find "models/$GROUP/ac_small_rho1e-5_seed0" -path '*step1000000*' -type d 2>/dev/null | head -1 | grep -q .; then
  log "ABORT: Small missing step1000000"
  exit 1
fi

for arm in large combined; do
  log "START $arm"
  set +e
  bash scripts/run_ac_latent_balls_1m.sh "$arm" 0 1000000 >"runs/$GROUP/_chain/launcher_${arm}.log" 2>&1
  ec=$?
  set -e
  log "END $arm exit_code=$ec"
  if [[ "$ec" -ne 0 ]]; then
    log "ABORT after $arm"
    exit "$ec"
  fi
done
log "CONTINUE CHAIN COMPLETE"
uv run python scripts/summarize_ac_latent_balls.py | tee -a "$LOG" || log "WARN: summarize failed"
log "summary attempted"

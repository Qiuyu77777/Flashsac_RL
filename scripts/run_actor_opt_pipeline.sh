#!/usr/bin/env bash
# Serial full-1M Actor-opt pipeline: AGC → ASS → KL → NATR.
# Auto-continues without interactive confirm. Resumes from last successful stage.
# Abort on failure; never skip a failed method.
#
# Usage:
#   bash scripts/run_actor_opt_pipeline.sh [--from METHOD] [--only METHOD] [--seed N]
# Env:
#   CUDA_VISIBLE_DEVICES  (default 0)
#   GROUP_NAME            (default sched_actor_opt_1m)
#   ACTOR_OPT_STEPS       (default 1000000; short runs NOT for formal use)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

GROUP="${GROUP_NAME:-sched_actor_opt_1m}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
SEED=0
STEPS="${ACTOR_OPT_STEPS:-1000000}"
FROM=""
ONLY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

METHODS=(agc ass kl natr)
SUMMARY="runs/$GROUP/summary"
STATE="$SUMMARY/pipeline_state.json"
CHAIN_LOG="$SUMMARY/pipeline.log"
mkdir -p "$SUMMARY" \
  "runs/$GROUP/actor_opt_agc_seed${SEED}" \
  "runs/$GROUP/actor_opt_ass_seed${SEED}" \
  "runs/$GROUP/actor_opt_kl_seed${SEED}" \
  "runs/$GROUP/actor_opt_natr_seed${SEED}" \
  "$SUMMARY"

log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$CHAIN_LOG"; }

# Init / load state
if [[ ! -f "$STATE" ]]; then
  python3 - <<PY
import json
from pathlib import Path
p = Path("$STATE")
p.write_text(json.dumps({
  "group": "$GROUP",
  "seed": int("$SEED"),
  "steps": int("$STEPS"),
  "order": ["agc", "ass", "kl", "natr"],
  "completed": [],
  "failed": None,
  "last_success": None,
  "status": "init",
}, indent=2) + "\n")
PY
fi

method_done() {
  local m="$1"
  python3 - <<PY
import json
from pathlib import Path
st = json.loads(Path("$STATE").read_text())
meta = Path("runs/$GROUP/actor_opt_${m}_seed${SEED}/_launch_meta/run_meta.txt")
ok_meta = meta.exists() and any(l.strip()=="exit_code=0" for l in meta.read_text().splitlines())
print("yes" if ("$m" in st.get("completed", []) or ok_meta) else "no")
PY
}

mark_done() {
  local m="$1"
  python3 - <<PY
import json
from pathlib import Path
p = Path("$STATE")
st = json.loads(p.read_text())
if "$m" not in st["completed"]:
    st["completed"].append("$m")
st["last_success"] = "$m"
st["failed"] = None
st["status"] = "running"
p.write_text(json.dumps(st, indent=2) + "\n")
PY
}

mark_fail() {
  local m="$1"
  local ec="$2"
  python3 - <<PY
import json
from pathlib import Path
p = Path("$STATE")
st = json.loads(p.read_text())
st["failed"] = {"method": "$m", "exit_code": int("$ec")}
st["status"] = "aborted"
p.write_text(json.dumps(st, indent=2) + "\n")
PY
}

export CUDA_VISIBLE_DEVICES="$GPU"
export GROUP_NAME="$GROUP"

log "PIPELINE START group=$GROUP seed=$SEED steps=$STEPS gpu=$GPU git=$(git rev-parse HEAD 2>/dev/null || echo NA)"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv | tee -a "$CHAIN_LOG" || true

# Resolve method list
RUN_LIST=()
if [[ -n "$ONLY" ]]; then
  RUN_LIST=("$ONLY")
else
  start=0
  if [[ -n "$FROM" ]]; then
    for i in "${!METHODS[@]}"; do
      if [[ "${METHODS[$i]}" == "$FROM" ]]; then start=$i; break; fi
    done
  fi
  for ((i=start; i<${#METHODS[@]}; i++)); do
    RUN_LIST+=("${METHODS[$i]}")
  done
fi

for METHOD in "${RUN_LIST[@]}"; do
  if [[ "$(method_done "$METHOD")" == "yes" ]]; then
    log "SKIP $METHOD (already completed successfully)"
    mark_done "$METHOD"
    continue
  fi
  log "START $METHOD (full ${STEPS} steps)"
  set +e
  bash scripts/run_actor_opt_1m.sh "$METHOD" "$SEED" "$STEPS"
  EC=$?
  set -e
  log "END $METHOD exit_code=$EC"
  if [[ "$EC" -ne 0 ]]; then
    mark_fail "$METHOD" "$EC"
    log "ABORT pipeline at $METHOD (exit=$EC). last_success=$(python3 -c "import json;print(json.load(open('$STATE')).get('last_success'))")"
    log "Resume with: GROUP_NAME=$GROUP CUDA_VISIBLE_DEVICES=$GPU bash scripts/run_actor_opt_pipeline.sh --from $METHOD --seed $SEED"
    exit "$EC"
  fi
  mark_done "$METHOD"
  # Per-method mini report
  uv run python scripts/summarize_actor_opt.py --group "$GROUP" --seed "$SEED" --method "$METHOD" || true
done

python3 - <<PY
import json
from pathlib import Path
p = Path("$STATE")
st = json.loads(p.read_text())
st["status"] = "complete"
p.write_text(json.dumps(st, indent=2) + "\n")
PY

log "ALL METHODS COMPLETE — writing summary"
uv run python scripts/summarize_actor_opt.py --group "$GROUP" --seed "$SEED" --final
log "PIPELINE DONE"

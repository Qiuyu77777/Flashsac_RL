#!/usr/bin/env bash
# Serial full-1M KL improvements: Adapt → Backtrack → Robust → Hybrid.
# Auto-continues; resumes from last successful stage. No short runs.
#
# Usage:
#   bash scripts/run_kl_improvements_1m.sh [--from METHOD] [--only METHOD] [--seed N]
# Env: CUDA_VISIBLE_DEVICES (default 0), GROUP_NAME (default sched_actor_opt_1m)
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

METHODS=(kl_adaptive kl_backtrack kl_robust kl_hybrid)
SUMMARY="runs/$GROUP/summary"
STATE="$SUMMARY/kl_improvements_pipeline_state.json"
CHAIN_LOG="$SUMMARY/kl_improvements_pipeline.log"
mkdir -p "$SUMMARY"
for m in "${METHODS[@]}"; do
  mkdir -p "runs/$GROUP/actor_opt_${m}_seed${SEED}"
done

log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$CHAIN_LOG"; }

if [[ ! -f "$STATE" ]]; then
  python3 - <<PY
import json
from pathlib import Path
Path("$STATE").write_text(json.dumps({
  "group": "$GROUP", "seed": int("$SEED"), "steps": int("$STEPS"),
  "order": ["kl_adaptive", "kl_backtrack", "kl_robust", "kl_hybrid"],
  "completed": [], "failed": None, "last_success": None, "status": "init",
  "refs": {"ac": 15323.5, "original_kl": 15422.5},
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
# also require TB events for completeness
tb = list(Path("runs/$GROUP/actor_opt_${m}_seed${SEED}").rglob("events.out.tfevents*")) if Path("runs/$GROUP/actor_opt_${m}_seed${SEED}").exists() else []
print("yes" if (("$m" in st.get("completed", []) or ok_meta) and (ok_meta and tb)) or ("$m" in st.get("completed", []) and ok_meta) else "no")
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
  local m="$1"; local ec="$2"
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

log "KL-IMPROVEMENTS PIPELINE START group=$GROUP seed=$SEED steps=$STEPS gpu=$GPU git=$(git rev-parse HEAD 2>/dev/null || echo NA)"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv | tee -a "$CHAIN_LOG" || true

# Refuse to clobber completed historical original KL / A+C
for protect in actor_opt_kl_seed0; do
  if [[ -f "runs/$GROUP/$protect/_launch_meta/run_meta.txt" ]] && grep -q '^exit_code=0$' "runs/$GROUP/$protect/_launch_meta/run_meta.txt"; then
    log "Protected completed run intact: $protect"
  fi
done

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
  for ((i=start; i<${#METHODS[@]}; i++)); do RUN_LIST+=("${METHODS[$i]}"); done
fi

for METHOD in "${RUN_LIST[@]}"; do
  if [[ "$(method_done "$METHOD")" == "yes" ]]; then
    log "SKIP $METHOD (already completed)"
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
    log "ABORT at $METHOD. Resume: GROUP_NAME=$GROUP CUDA_VISIBLE_DEVICES=$GPU bash scripts/run_kl_improvements_1m.sh --from $METHOD --seed $SEED"
    exit "$EC"
  fi
  # completeness: TB + exit 0
  if ! find "runs/$GROUP/actor_opt_${METHOD}_seed${SEED}" -name 'events.out.tfevents*' | grep -q .; then
    mark_fail "$METHOD" 4
    log "ABORT: missing tensorboard events for $METHOD"
    exit 4
  fi
  mark_done "$METHOD"
  uv run python scripts/summarize_kl_improvements.py --group "$GROUP" --seed "$SEED" --method "$METHOD" || true
done

python3 - <<PY
import json
from pathlib import Path
p = Path("$STATE")
st = json.loads(p.read_text())
st["status"] = "complete"
p.write_text(json.dumps(st, indent=2) + "\n")
PY

log "ALL KL IMPROVEMENTS COMPLETE — final summary"
uv run python scripts/summarize_kl_improvements.py --group "$GROUP" --seed "$SEED" --final
log "PIPELINE DONE"

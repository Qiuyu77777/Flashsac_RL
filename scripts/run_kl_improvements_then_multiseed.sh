#!/usr/bin/env bash
# Full chain:
#   1) KL-Adapt → Backtrack → Robust → Hybrid (seed0, full 1M each)
#   2) Pick multi-seed method:
#        - if any screen method Final Return > Original KL (15422.5): best of those
#        - else: original method=kl (3 seeds; seed0 usually already done)
#   3) Run that method for seeds 0,1,2 (skip completed)
#   4) Write comparison vs A+C / Original KL
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

GROUP="${GROUP_NAME:-sched_actor_opt_1m}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
STEPS="${ACTOR_OPT_STEPS:-1000000}"
FROM="${FROM_METHOD:-kl_adaptive}"
SEEDS=(0 1 2)

SUMMARY="runs/$GROUP/summary"
CHAIN_LOG="$SUMMARY/kl_full_chain.log"
STATE="$SUMMARY/kl_full_chain_state.json"
mkdir -p "$SUMMARY"

log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$CHAIN_LOG"; }

export CUDA_VISIBLE_DEVICES="$GPU"
export GROUP_NAME="$GROUP"

if [[ ! -f "$STATE" ]]; then
  python3 - <<PY
import json
from pathlib import Path
Path("$STATE").write_text(json.dumps({
  "status": "init",
  "phase": "screen",
  "best_method": None,
  "multiseed_completed": [],
  "failed": None,
}, indent=2)+"\n")
PY
fi

log "FULL CHAIN START gpu=$GPU from=$FROM steps=$STEPS git=$(git rev-parse HEAD 2>/dev/null || echo NA)"
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv | tee -a "$CHAIN_LOG" || true

# ---- Phase 1: four screen methods ----
phase=$(python3 -c "import json;print(json.load(open('$STATE')).get('phase','screen'))")
if [[ "$phase" == "screen" || "$phase" == "init" ]]; then
  log "PHASE1 screen methods (Adapt→Backtrack→Robust→Hybrid)"
  set +e
  bash scripts/run_kl_improvements_1m.sh --from "$FROM" --seed 0 --steps "$STEPS"
  EC=$?
  set -e
  if [[ "$EC" -ne 0 ]]; then
    python3 - <<PY
import json
from pathlib import Path
p=Path("$STATE"); st=json.loads(p.read_text())
st["status"]="aborted"; st["failed"]={"phase":"screen","exit_code":$EC}
p.write_text(json.dumps(st, indent=2)+"\n")
PY
    log "ABORT in screen phase exit=$EC"
    exit "$EC"
  fi
  python3 - <<PY
import json
from pathlib import Path
p=Path("$STATE"); st=json.loads(p.read_text())
st["phase"]="multiseed"; st["status"]="running"
p.write_text(json.dumps(st, indent=2)+"\n")
PY
fi

# ---- Phase 2: pick best ----
# Rule: if no screen method beats Original KL (15422.5), fall back to method=kl
BEST=$(uv run python scripts/summarize_kl_best_multiseed.py --group "$GROUP" --pick-only)
REASON=$(python3 - <<PY
import json
from pathlib import Path
p = Path("runs/$GROUP/summary/kl_best_method.json")
print(json.loads(p.read_text()).get("reason", "") if p.exists() else "")
PY
)
FALLBACK=$(python3 - <<PY
import json
from pathlib import Path
p = Path("runs/$GROUP/summary/kl_best_method.json")
print(json.loads(p.read_text()).get("fallback_to_original_kl", False) if p.exists() else False)
PY
)
log "MULTI-SEED METHOD: $BEST (fallback_to_original_kl=$FALLBACK)"
log "SELECTION: $REASON"
python3 - <<PY
import json
from pathlib import Path
p=Path("$STATE"); st=json.loads(p.read_text())
st["best_method"]="$BEST"
st["fallback_to_original_kl"] = str("$FALLBACK").lower() in ("true", "1")
st["selection_reason"] = """$REASON"""
st["phase"]="multiseed"
p.write_text(json.dumps(st, indent=2)+"\n")
PY

# ---- Phase 3: 3 seeds ----
for SEED in "${SEEDS[@]}"; do
  EXP="actor_opt_${BEST}_seed${SEED}"
  META="runs/$GROUP/$EXP/_launch_meta/run_meta.txt"
  if [[ -f "$META" ]] && grep -q '^exit_code=0$' "$META"; then
    log "SKIP multiseed $BEST seed=$SEED (already complete)"
    python3 - <<PY
import json
from pathlib import Path
p=Path("$STATE"); st=json.loads(p.read_text())
if $SEED not in st.get("multiseed_completed", []):
    st.setdefault("multiseed_completed", []).append($SEED)
p.write_text(json.dumps(st, indent=2)+"\n")
PY
    continue
  fi
  log "START multiseed $BEST seed=$SEED (full $STEPS)"
  set +e
  bash scripts/run_actor_opt_1m.sh "$BEST" "$SEED" "$STEPS"
  EC=$?
  set -e
  log "END multiseed $BEST seed=$SEED exit=$EC"
  if [[ "$EC" -ne 0 ]]; then
    python3 - <<PY
import json
from pathlib import Path
p=Path("$STATE"); st=json.loads(p.read_text())
st["status"]="aborted"
st["failed"]={"phase":"multiseed","method":"$BEST","seed":$SEED,"exit_code":$EC}
p.write_text(json.dumps(st, indent=2)+"\n")
PY
    log "ABORT multiseed at seed=$SEED. Resume re-runs this script (completed seeds skipped)."
    exit "$EC"
  fi
  python3 - <<PY
import json
from pathlib import Path
p=Path("$STATE"); st=json.loads(p.read_text())
if $SEED not in st.get("multiseed_completed", []):
    st.setdefault("multiseed_completed", []).append($SEED)
p.write_text(json.dumps(st, indent=2)+"\n")
PY
done

log "Writing final multi-seed comparison"
uv run python scripts/summarize_kl_best_multiseed.py --group "$GROUP" --method "$BEST" --seeds 0,1,2
python3 - <<PY
import json
from pathlib import Path
p=Path("$STATE"); st=json.loads(p.read_text())
st["status"]="complete"; st["phase"]="done"
p.write_text(json.dumps(st, indent=2)+"\n")
PY
log "FULL CHAIN DONE best=$BEST"

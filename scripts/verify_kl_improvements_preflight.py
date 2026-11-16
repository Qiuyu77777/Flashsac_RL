#!/usr/bin/env python3
"""Preflight for KL improvements serial 1M pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
GROUP = ROOT / "runs" / "sched_actor_opt_1m"
METHODS = ("kl_adaptive", "kl_backtrack", "kl_robust", "kl_hybrid")


def main() -> int:
    errors: list[str] = []
    notes: list[str] = []
    sys.path.insert(0, str(ROOT))
    from flash_rl.agents.flashSAC.actor_opt import build_actor_opt_controller

    # original kl preserved
    ctrl_kl = build_actor_opt_controller(SimpleNamespace(actor_opt_method="kl"))
    if ctrl_kl is None or ctrl_kl.method_name != "kl":
        errors.append("original kl factory broken")
    else:
        notes.append("original method=kl preserved")

    for m in METHODS:
        ctrl = build_actor_opt_controller(SimpleNamespace(actor_opt_method=m))
        if ctrl is None or ctrl.method_name not in (m, "kl_adaptive"):
            errors.append(f"factory failed for {m}")
        else:
            notes.append(f"factory ok: {m} → {type(ctrl).__name__}")

    # protect historical
    for name in ("actor_opt_kl_seed0", "actor_opt_agc_seed0", "actor_opt_ass_seed0", "actor_opt_natr_seed0"):
        p = GROUP / name / "_launch_meta" / "run_meta.txt"
        if p.exists() and "exit_code=0" in p.read_text():
            notes.append(f"protected completed: {name}")

    for m in METHODS:
        d = GROUP / f"actor_opt_{m}_seed0"
        d.mkdir(parents=True, exist_ok=True)
        notes.append(f"exp dir ready: {d.relative_to(ROOT)}")
    (GROUP / "summary").mkdir(parents=True, exist_ok=True)

    for rel in (
        "scripts/run_kl_improvements_1m.sh",
        "scripts/run_actor_opt_1m.sh",
        "scripts/summarize_kl_improvements.py",
        "docs/kl_improvement_audit.md",
    ):
        if not (ROOT / rel).exists():
            errors.append(f"missing {rel}")

    try:
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv",
            ],
            text=True,
        )
        notes.append("GPU:\n" + gpu.strip())
    except Exception as e:  # noqa: BLE001
        errors.append(f"nvidia-smi failed: {e}")

    # estimate wall from original KL ~6.1h × 4
    notes.append("Estimated total wall ≈ 4 × ~6h ≈ 24h (KL-like SPS); Adapt/Hybrid similar, Robust slightly higher fwd cost")

    report = {
        "ok": not errors,
        "errors": errors,
        "notes": notes,
        "methods": list(METHODS),
        "refs": {"ac": 15323.5, "original_kl": 15422.5},
        "launch": "CUDA_VISIBLE_DEVICES=0 bash scripts/run_kl_improvements_1m.sh --seed 0",
        "resume": "bash scripts/run_kl_improvements_1m.sh --from <method> --seed 0",
    }
    out = GROUP / "summary" / "kl_improvements_preflight.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

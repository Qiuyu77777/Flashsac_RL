#!/usr/bin/env python3
"""Stage-0 preflight for Actor-opt serial 1M pipeline."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
GROUP = ROOT / "runs" / "sched_actor_opt_1m"
METHODS = ("agc", "ass", "kl", "natr")


def main() -> int:
    errors: list[str] = []
    notes: list[str] = []

    sys.path.insert(0, str(ROOT))
    from flash_rl.agents.flashSAC.actor_opt import build_actor_opt_controller
    from flash_rl.agents.flashSAC.agent import FlashSACConfig

    fields = {f.name: f for f in dataclasses.fields(FlashSACConfig)}
    if fields["actor_opt_method"].default != "none":
        errors.append(
            f"default actor_opt_method={fields['actor_opt_method'].default!r} (want none)"
        )
    else:
        notes.append("FlashSACConfig.actor_opt_method default = none")

    for m in METHODS:
        ctrl = build_actor_opt_controller(SimpleNamespace(actor_opt_method=m))
        if ctrl is None or ctrl.method_name != m:
            errors.append(f"factory failed for {m}")
        else:
            notes.append(f"factory ok: {m} → {type(ctrl).__name__}")

    if build_actor_opt_controller(SimpleNamespace(actor_opt_method="none")) is not None:
        errors.append("method=none must return None controller")

    notes.append("methods mutually exclusive via single actor_opt_method (no fusion)")

    for m in METHODS:
        d = GROUP / f"actor_opt_{m}_seed0"
        d.mkdir(parents=True, exist_ok=True)
        notes.append(f"exp dir ready: {d.relative_to(ROOT)}")
    (GROUP / "summary").mkdir(parents=True, exist_ok=True)

    protected = [
        "sched_ac_fixed_1m",
        "sched_ag_ldc_1m",
        "sched_ag_ldc_v2_1m",
    ]
    for name in protected:
        p = ROOT / "runs" / name
        notes.append(
            f"protected historical path {'intact' if p.exists() else 'absent'}: {name}"
        )

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv",
            ],
            text=True,
        )
        notes.append("GPU:\n" + out.strip())
    except Exception as e:  # noqa: BLE001
        errors.append(f"nvidia-smi failed: {e}")

    for rel in (
        "scripts/run_actor_opt_1m.sh",
        "scripts/run_actor_opt_pipeline.sh",
        "scripts/summarize_actor_opt.py",
        "docs/actor_opt_design.md",
    ):
        if not (ROOT / rel).exists():
            errors.append(f"missing {rel}")

    # Completed-run guard present in launch script
    launch = (ROOT / "scripts/run_actor_opt_1m.sh").read_text()
    if "Refusing to overwrite completed run" not in launch:
        errors.append("overwrite guard missing in run_actor_opt_1m.sh")
    pipe = (ROOT / "scripts/run_actor_opt_pipeline.sh").read_text()
    if "method_done" not in pipe or "--from" not in pipe:
        errors.append("resume hooks missing in pipeline script")

    report = {
        "ok": not errors,
        "errors": errors,
        "notes": notes,
        "group": str(GROUP.relative_to(ROOT)),
        "methods": list(METHODS),
        "default_method": fields["actor_opt_method"].default,
        "resume": (
            "GROUP_NAME=sched_actor_opt_1m CUDA_VISIBLE_DEVICES=<gpu> "
            "bash scripts/run_actor_opt_pipeline.sh --from <failed_or_next_method> --seed 0"
        ),
    }
    out_path = GROUP / "summary" / "preflight.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

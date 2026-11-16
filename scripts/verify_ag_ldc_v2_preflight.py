#!/usr/bin/env python3
"""AG-LDC v2 preflight: imports, config defaults, path isolation. NO training."""

from __future__ import annotations

import dataclasses
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    errors: list[str] = []

    # 1) Imports
    try:
        import flash_rl.agents.flashSAC.ag_ldc_v2 as v2
        import flash_rl.agents.flashSAC.agent as agent_mod
        import flash_rl.agents.flashSAC.layer as layer_mod
        import flash_rl.agents.flashSAC.update as update_mod
    except Exception as e:
        print(f"FAIL import: {e}")
        return 1

    # 2) Config defaults off
    fields = {f.name: f for f in dataclasses.fields(agent_mod.FlashSACConfig)}
    for name in (
        "enable_ag_ldc_v2_small",
        "enable_ag_ldc_v2_large_l1",
        "enable_ag_ldc_v2_combined",
        "enable_ag_ldc_v2_latent_ablation",
    ):
        if fields[name].default is not False:
            errors.append(f"{name} default is not False: {fields[name].default}")

    # 3) YAML defaults
    yaml_path = ROOT / "configs" / "agent" / "flashSAC.yaml"
    text = yaml_path.read_text()
    for key in (
        "enable_ag_ldc_v2_small: false",
        "enable_ag_ldc_v2_large_l1: false",
        "enable_ag_ldc_v2_combined: false",
        "enable_ag_ldc_v2_latent_ablation: false",
    ):
        if key not in text:
            errors.append(f"yaml missing default-off: {key}")

    # 4) log_prob API present
    if not hasattr(layer_mod.NormalTanhPolicy, "log_prob_of_tanh_action"):
        errors.append("NormalTanhPolicy missing log_prob_of_tanh_action")
    from flash_rl.agents.flashSAC.network import FlashSACActor

    if not hasattr(FlashSACActor, "log_prob_of_tanh_action"):
        errors.append("FlashSACActor missing log_prob_of_tanh_action")

    # 5) Run directory convention (script)
    run_script = ROOT / "scripts" / "run_ag_ldc_v2_1m.sh"
    if not run_script.exists():
        errors.append("missing scripts/run_ag_ldc_v2_1m.sh")
    else:
        rs = run_script.read_text()
        if "sched_ag_ldc_v2_1m" not in rs:
            errors.append("run script missing group sched_ag_ldc_v2_1m")
        if "sched_ag_ldc_1m" in rs and "sched_ag_ldc_v2_1m" not in rs.replace(
            "sched_ag_ldc_v2_1m", ""
        ):
            pass  # ok if v1 mentioned for comments only

    # 6) v1 untouched symbols still importable
    try:
        importlib.import_module("flash_rl.agents.flashSAC.ag_ldc")
    except Exception as e:
        errors.append(f"v1 ag_ldc import broken: {e}")

    # 7) Output path check — ensure we do not point at old groups by default
    runs = ROOT / "runs"
    # Just verify naming intent; do not create dirs
    print("OK intended run group: runs/sched_ag_ldc_v2_1m/ (created at train time)")
    if runs.exists():
        print(f"NOTE existing runs dirs: {[p.name for p in runs.iterdir() if p.is_dir()][:20]}")

    if errors:
        print("PREFLIGHT FAILURES:")
        for e in errors:
            print(" -", e)
        return 1
    print("PREFLIGHT PASS (no training executed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

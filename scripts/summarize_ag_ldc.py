#!/usr/bin/env python3
"""Summarize AG-LDC 1M seed0 arms vs formal A+C 15323.5."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
GROUP = ROOT / "runs" / "sched_ag_ldc_1m"
AC_REF = 15323.5

ARMS = {
    "Large-only": "ag_ldc_large_only_seed0",
    "Small-only": "ag_ldc_small_only_seed0",
    "Combined": "ag_ldc_combined_seed0",
}


def _meta(exp: str) -> dict[str, str]:
    p = GROUP / exp / "_launch_meta" / "run_meta.txt"
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def _tb_dir(exp: str) -> Path | None:
    d = GROUP / exp
    if not d.exists():
        return None
    evs = sorted(d.rglob("events.out.tfevents*"), key=lambda p: p.stat().st_mtime)
    return evs[-1].parent if evs else None


def _scalars(ea: EventAccumulator, tag: str) -> list[tuple[int, float]]:
    if tag not in ea.Tags().get("scalars", []):
        return []
    return [(e.step, float(e.value)) for e in ea.Scalars(tag)]


def summarize_arm(name: str, exp: str) -> dict:
    meta = _meta(exp)
    ok = meta.get("exit_code") == "0"
    row: dict = {"arm": name, "exp": exp, "ok": ok, "meta": meta}
    td = _tb_dir(exp)
    if td is None:
        row["error"] = "no_tb"
        return row
    ea = EventAccumulator(str(td), size_guidance={"scalars": 0})
    ea.Reload()
    rets = _scalars(ea, "avg_return")
    row["return_series"] = rets
    if rets:
        row["final_return"] = rets[-1][1]
        row["final_step"] = rets[-1][0]
    for tag in [
        "ag_ldc/overhead_ms",
        "ag_ldc/L_adv",
        "ag_ldc/L_supp",
        "ag_ldc/ESS_frac",
        "ag_ldc/support_violation_rate",
        "ag_ldc/violation_rate_res",
        "ag_ldc/pred_loss",
        "actor/loss",
        "critic/loss",
    ]:
        xs = _scalars(ea, tag)
        if xs:
            vals = [v for _, v in xs]
            row[tag] = {"mean": sum(vals) / len(vals), "last": vals[-1], "n": len(vals)}
    if meta.get("started_utc") and meta.get("ended_utc"):
        try:
            t0 = datetime.strptime(meta["started_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            t1 = datetime.strptime(meta["ended_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            wall = (t1 - t0).total_seconds()
            row["wall_sec"] = wall
            if wall > 0:
                row["env_steps_per_sec"] = 1_000_000 / wall
        except ValueError:
            pass
    return row


def main() -> None:
    report_dir = GROUP / "_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    data = {name: summarize_arm(name, exp) for name, exp in ARMS.items()}

    md = [f"# AG-LDC 1M seed0 summary\n", f"Generated UTC: {stamp}", f"Formal A+C reference: **{AC_REF}**\n"]
    md.append("| Arm | Final avg_return | vs A+C | OK | sps |")
    md.append("|---|---:|---:|---|---:|")
    for name, row in data.items():
        fr = row.get("final_return")
        delta = (fr - AC_REF) if fr is not None else None
        sps = row.get("env_steps_per_sec")
        md.append(
            f"| {name} | {fr if fr is not None else 'NA'} | "
            f"{delta if delta is not None else 'NA'} | {row.get('ok')} | "
            f"{sps if sps is not None else 'NA'} |"
        )
    md.append("\n## Notes\n")
    md.append("- Large-only = Dynamics-Consistency Reweighting")
    md.append("- Small-only = Local Advantage Guidance")
    md.append("- Combined = Guidance + Empirical Support Constraint on z_hat_pi")
    md_path = report_dir / f"ag_ldc_summary_{stamp}.md"
    md_path.write_text("\n".join(md) + "\n")
    (report_dir / "latest.md").write_text(md_path.read_text())

    json_path = report_dir / f"ag_ldc_summary_{stamp}.json"
    json_path.write_text(json.dumps(data, indent=2, default=str))

    csv_path = report_dir / f"ag_ldc_summary_{stamp}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "final_return", "delta_ac", "ok", "sps"])
        for name, row in data.items():
            fr = row.get("final_return")
            w.writerow([name, fr, (fr - AC_REF) if fr is not None else None, row.get("ok"), row.get("env_steps_per_sec")])
    (report_dir / "latest.csv").write_text(csv_path.read_text())
    print(md_path.read_text())
    print("wrote", md_path, csv_path)


if __name__ == "__main__":
    main()

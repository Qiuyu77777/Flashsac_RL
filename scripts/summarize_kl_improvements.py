#!/usr/bin/env python3
"""Summarize KL improvement 1M arms vs A+C and original KL."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
AC_REF = 15323.5
KL_REF = 15422.5
METHODS = ("kl_adaptive", "kl_backtrack", "kl_robust", "kl_hybrid")

TAGS = [
    "actor_opt/kl",
    "actor_opt/kl_triggered",
    "actor_opt/alpha",
    "actor_opt/kl_tries",
    "actor_opt/delta",
    "actor_opt/delta_next",
    "actor_opt/kl_skipped",
    "actor_opt/skip_rate",
    "actor_opt/accept_rate",
    "actor_opt/backtrack_rate",
    "actor_opt/kl_mean",
    "actor_opt/kl_robust",
    "actor_opt/kl_p95",
    "actor_opt/kl_std",
    "actor_opt/extra_forwards",
    "actor_opt/constrain_rate",
]


def _meta(group: Path, exp: str) -> dict[str, str]:
    p = group / exp / "_launch_meta" / "run_meta.txt"
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def _tb_dir(group: Path, exp: str) -> Path | None:
    d = group / exp
    if not d.exists():
        return None
    evs = sorted(d.rglob("events.out.tfevents*"), key=lambda p: p.stat().st_mtime)
    return evs[-1].parent if evs else None


def _scalars(ea: EventAccumulator, tag: str):
    if tag not in ea.Tags().get("scalars", []):
        return []
    return [(e.step, float(e.value)) for e in ea.Scalars(tag)]


def _auc(series):
    if len(series) < 2:
        return series[0][1] if series else None
    area = 0.0
    for (s0, v0), (s1, v1) in zip(series[:-1], series[1:]):
        area += 0.5 * (v0 + v1) * (s1 - s0)
    span = series[-1][0] - series[0][0]
    return area / span if span > 0 else None


def summarize_exp(group: Path, method: str, seed: int) -> dict:
    exp = f"actor_opt_{method}_seed{seed}"
    meta = _meta(group, exp)
    ok = meta.get("exit_code") == "0"
    row: dict = {"method": method, "exp": exp, "ok": ok, "meta": meta}
    td = _tb_dir(group, exp)
    if td is None:
        row["error"] = "no_tb"
        return row
    ea = EventAccumulator(str(td), size_guidance={"scalars": 0})
    ea.Reload()
    rets = _scalars(ea, "avg_return")
    if rets:
        row["final_return"] = rets[-1][1]
        row["final_step"] = rets[-1][0]
        row["auc"] = _auc(rets)
    for tag in TAGS:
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
            steps = int(meta.get("steps", "1000000"))
            if wall > 0:
                row["env_steps_per_sec"] = steps / wall
        except ValueError:
            pass
    return row


def write_reports(group: Path, seed: int, rows: list[dict], final: bool) -> None:
    summary = group / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (summary / "kl_improvements_data_latest.json").write_text(
        json.dumps(rows, indent=2, default=str) + "\n"
    )

    def trig(r):
        t = r.get("actor_opt/kl_triggered")
        return t["mean"] if isinstance(t, dict) else None

    md = [
        f"# KL Improvements 1M seed{seed}\n",
        f"Generated UTC: {stamp}",
        f"A+C ref: **{AC_REF}** | Original KL ref: **{KL_REF}**\n",
        "| Method | Final Return | AUC | Wall (h) | SPS | KL Trigger | OK |",
        "|---|---:|---:|---:|---:|---:|:---:|",
        f"| A+C | {AC_REF:.1f} | — | — | — | — | ref |",
        f"| Original KL | {KL_REF:.1f} | 11581 | 6.1 | 46 | ~0.017 | ref |",
    ]
    for r in rows:
        fr = r.get("final_return")
        auc = r.get("auc")
        wall = r.get("wall_sec")
        sps = r.get("env_steps_per_sec")
        tr = trig(r)
        md.append(
            "| {m} | {fr} | {auc} | {wall} | {sps} | {tr} | {ok} |".format(
                m=r["method"],
                fr=f"{fr:.1f}" if isinstance(fr, (int, float)) else "—",
                auc=f"{auc:.1f}" if isinstance(auc, (int, float)) else "—",
                wall=f"{wall/3600:.2f}" if isinstance(wall, (int, float)) else "—",
                sps=f"{sps:.1f}" if isinstance(sps, (int, float)) else "—",
                tr=f"{tr:.4f}" if isinstance(tr, (int, float)) else "—",
                ok="yes" if r.get("ok") else "no",
            )
        )

    md.append("\n## Deltas\n")
    for r in rows:
        fr = r.get("final_return")
        if isinstance(fr, (int, float)):
            md.append(
                f"- **{r['method']}**: vs A+C {fr-AC_REF:+.1f}, vs Original KL {fr-KL_REF:+.1f}"
            )

    md.append("\n## Mechanism stats\n")
    for r in rows:
        md.append(f"### {r['method']}")
        if r.get("error"):
            md.append(f"- error: {r['error']}")
            continue
        for k, v in r.items():
            if k.startswith("actor_opt/") and isinstance(v, dict):
                md.append(f"- `{k}`: mean={v['mean']:.4g}, last={v['last']:.4g}")
        md.append("")

    if final:
        md.append("## Multi-seed recommendation\n")
        beat_kl = [
            r["method"]
            for r in rows
            if r.get("ok") and isinstance(r.get("final_return"), (int, float)) and r["final_return"] >= KL_REF
        ]
        beat_ac = [
            r["method"]
            for r in rows
            if r.get("ok") and isinstance(r.get("final_return"), (int, float)) and r["final_return"] >= AC_REF
        ]
        md.append(f"- Beat A+C: {', '.join(beat_ac) or 'none'}")
        md.append(f"- Beat Original KL: {', '.join(beat_kl) or 'none'}")
        md.append(
            "- Prefer multi-seed for methods that beat Original KL on seed0; "
            "otherwise treat as negative ablation."
        )

    text = "\n".join(md) + "\n"
    (summary / "kl_improvements_summary.md").write_text(text)
    (summary / f"kl_improvements_summary_{stamp}.md").write_text(text)
    with (summary / "kl_improvements_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "final_return", "auc", "wall_sec", "sps", "delta_ac", "delta_kl", "ok"])
        w.writerow(["A+C", AC_REF, "", "", "", 0, "", "ref"])
        w.writerow(["original_kl", KL_REF, 11581, 6.06 * 3600, 45.8, KL_REF - AC_REF, 0, "ref"])
        for r in rows:
            fr = r.get("final_return")
            w.writerow(
                [
                    r["method"],
                    fr if fr is not None else "",
                    r.get("auc", ""),
                    r.get("wall_sec", ""),
                    r.get("env_steps_per_sec", ""),
                    (fr - AC_REF) if isinstance(fr, (int, float)) else "",
                    (fr - KL_REF) if isinstance(fr, (int, float)) else "",
                    r.get("ok"),
                ]
            )
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="sched_actor_opt_1m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default=None)
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    group = ROOT / "runs" / args.group
    methods = [args.method] if args.method else list(METHODS)
    rows = [summarize_exp(group, m, args.seed) for m in methods]
    write_reports(group, args.seed, rows, final=bool(args.final) or args.method is None)


if __name__ == "__main__":
    main()

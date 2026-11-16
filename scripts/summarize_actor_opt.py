#!/usr/bin/env python3
"""Summarize Actor-opt 1M arms vs formal A+C (15323.5)."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
AC_REF = 15323.5
METHODS = ("agc", "ass", "kl", "natr")

METHOD_TAGS = {
    "agc": [
        "actor_opt/clipped",
        "actor_opt/clip_ratio",
        "actor_opt/grad_norm",
        "actor_opt/tau",
        "actor_opt/warmup_active",
    ],
    "ass": [
        "actor_opt/alpha",
        "actor_opt/scaled",
        "actor_opt/scale_rate",
        "actor_opt/grad_cos",
        "actor_opt/grad_norm",
    ],
    "kl": [
        "actor_opt/kl",
        "actor_opt/alpha",
        "actor_opt/kl_tries",
        "actor_opt/kl_triggered",
        "actor_opt/constrain_rate",
    ],
    "natr": [
        "actor_opt/alpha",
        "actor_opt/scaled",
        "actor_opt/unstable",
        "actor_opt/grad_cos",
        "actor_opt/grad_z",
        "actor_opt/scale_rate",
    ],
}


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


def _scalars(ea: EventAccumulator, tag: str) -> list[tuple[int, float]]:
    if tag not in ea.Tags().get("scalars", []):
        return []
    return [(e.step, float(e.value)) for e in ea.Scalars(tag)]


def _auc(series: list[tuple[int, float]]) -> float | None:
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
    row["return_series_n"] = len(rets)
    if rets:
        row["final_return"] = rets[-1][1]
        row["final_step"] = rets[-1][0]
        row["auc"] = _auc(rets)
    for tag in METHOD_TAGS.get(method, []):
        xs = _scalars(ea, tag)
        if not xs:
            continue
        vals = [v for _, v in xs]
        row[tag] = {
            "mean": sum(vals) / len(vals),
            "last": vals[-1],
            "n": len(vals),
            "max": max(vals),
            "min": min(vals),
        }
    # SPS / wall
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
    for tag in ("actor/loss", "critic/loss", "sps", "update_time"):
        xs = _scalars(ea, tag)
        if xs:
            vals = [v for _, v in xs]
            row[tag] = {"mean": sum(vals) / len(vals), "last": vals[-1], "n": len(vals)}
    return row


def write_reports(group: Path, seed: int, rows: list[dict], final: bool) -> None:
    summary = group / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    data_path = summary / f"summary_data_{stamp}.json"
    data_path.write_text(json.dumps(rows, indent=2, default=str) + "\n")
    (summary / "summary_data_latest.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")

    md = [
        f"# Actor-opt 1M seed{seed} summary\n",
        f"Generated UTC: {stamp}",
        f"Formal A+C reference: **{AC_REF}**\n",
        "| Method | Final Return | AUC | Wall (h) | SPS | OK |",
        "|---|---:|---:|---:|---:|:---:|",
        f"| A+C | {AC_REF:.1f} | — | — | — | ref |",
    ]
    for r in rows:
        fr = r.get("final_return")
        auc = r.get("auc")
        wall = r.get("wall_sec")
        sps = r.get("env_steps_per_sec")
        md.append(
            "| {m} | {fr} | {auc} | {wall} | {sps} | {ok} |".format(
                m=r["method"].upper(),
                fr=f"{fr:.1f}" if isinstance(fr, (int, float)) else "—",
                auc=f"{auc:.1f}" if isinstance(auc, (int, float)) else "—",
                wall=f"{wall/3600:.2f}" if isinstance(wall, (int, float)) else "—",
                sps=f"{sps:.1f}" if isinstance(sps, (int, float)) else "—",
                ok="yes" if r.get("ok") else "no",
            )
        )
    md.append("\n## Method-specific stats\n")
    for r in rows:
        md.append(f"### {r['method'].upper()}")
        if r.get("error"):
            md.append(f"- error: {r['error']}")
            continue
        fr = r.get("final_return")
        if isinstance(fr, (int, float)):
            md.append(f"- Δ vs A+C: {fr - AC_REF:+.1f}")
        for k, v in r.items():
            if k.startswith("actor_opt/") and isinstance(v, dict):
                md.append(f"- `{k}`: mean={v['mean']:.4g}, last={v['last']:.4g}, n={v['n']}")
        md.append("")

    if final:
        md.append("## Multi-seed recommendation\n")
        good = []
        for r in rows:
            fr = r.get("final_return")
            if r.get("ok") and isinstance(fr, (int, float)) and fr >= AC_REF * 0.95:
                good.append(r["method"])
        if good:
            md.append(f"Candidates for multi-seed (≥95% of A+C): {', '.join(good)}")
        else:
            md.append("No method reached ≥95% of A+C on seed0; revisit hyperparameters before multi-seed.")

    text = "\n".join(md) + "\n"
    (summary / f"summary_{stamp}.md").write_text(text)
    (summary / "summary_latest.md").write_text(text)

    with (summary / "summary_latest.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "final_return", "auc", "wall_sec", "sps", "delta_ac", "ok"])
        w.writerow(["A+C", AC_REF, "", "", "", 0.0, "ref"])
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
                    r.get("ok"),
                ]
            )
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="sched_actor_opt_1m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default=None, help="single method mini-report")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    group = ROOT / "runs" / args.group
    methods = [args.method] if args.method else list(METHODS)
    rows = [summarize_exp(group, m, args.seed) for m in methods]
    write_reports(group, args.seed, rows, final=bool(args.final) or args.method is None)


if __name__ == "__main__":
    main()

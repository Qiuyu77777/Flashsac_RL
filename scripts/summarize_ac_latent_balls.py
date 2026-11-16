#!/usr/bin/env python3
"""Summarize A+C + Latent ball 1M runs vs formal fixed A+C 15323.5."""
from __future__ import annotations

import csv
import json
import statistics as stats
from datetime import datetime, timezone
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
GROUP = "sched_ac_latent_balls_1m"
OUT = ROOT / "runs" / GROUP / "_reports"
EVAL_STEPS = (100_000, 300_000, 500_000, 700_000, 1_000_000)
BASELINE_AC = 15323.509765625  # formal sched_ac_fixed_1m ac_fixed_beta02_seed0


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    return xs[int(q * (len(xs) - 1))]


def load_run(exp: str) -> dict:
    run_dir = ROOT / "runs" / GROUP / exp
    meta_path = run_dir / "_launch_meta" / "run_meta.txt"
    meta: dict[str, str] = {}
    if meta_path.exists():
        for line in meta_path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k] = v
    evs = list(run_dir.rglob("events.out.tfevents*"))
    out: dict = {"exp": exp, "meta": meta, "ok": False}
    if not evs:
        out["error"] = "no_tb"
        return out
    ea = EventAccumulator(str(evs[0].parent), size_guidance={"scalars": 100_000})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))
    # returns
    rets = {}
    if "avg_return" in tags:
        series = [(int(s.step), float(s.value)) for s in ea.Scalars("avg_return")]
        series.sort()
        out["return_series"] = series
        for target in EVAL_STEPS:
            # nearest at or after target, else closest
            cand = [v for st, v in series if st >= target - 1]
            if cand:
                rets[target] = cand[0]
            elif series:
                rets[target] = min(series, key=lambda x: abs(x[0] - target))[1]
        out["returns_at"] = rets
        if series:
            out["final_return"] = series[-1][1]
            out["final_step"] = series[-1][0]
    # latent stats
    latent = {}
    for t in [
        "latent/constraint_triggered",
        "latent/e_constraint_triggered",
        "latent/param_constraint_triggered",
        "latent/both_constraints_triggered",
        "latent/alpha",
        "latent/delta_e_full",
        "latent/param_rel_norm",
        "latent/param_rel_norm_applied",
        "latent/z_var",
        "latent/overhead_ms",
    ]:
        if t not in tags:
            continue
        vals = [float(s.value) for s in ea.Scalars(t)]
        if not vals:
            continue
        latent[t] = {
            "n": len(vals),
            "mean": stats.mean(vals),
            "median": stats.median(vals),
            "p10": _pct(vals, 0.1),
            "p90": _pct(vals, 0.9),
            "max": max(vals),
            "min": min(vals),
            "frac_lt_1": (sum(1 for v in vals if v < 1.0 - 1e-9) / len(vals))
            if t == "latent/alpha"
            else None,
        }
    out["latent"] = latent
    out["ok"] = meta.get("exit_code") == "0" and out.get("final_step", 0) >= 999_000
    # wall from meta timestamps if present
    try:
        t0 = datetime.strptime(meta["started_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        t1 = datetime.strptime(meta["ended_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        out["wall_sec"] = (t1 - t0).total_seconds()
    except Exception:
        out["wall_sec"] = None
    if out.get("wall_sec") and out["wall_sec"] > 0:
        out["env_steps_per_sec"] = 1_000_000 / out["wall_sec"]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arms = {
        "A+C + Small": "ac_small_rho1e-5_seed0",
        "A+C + Large": "ac_large_rho5e-5_seed0",
        "A+C + Combined": "ac_combined_rho5e-5_param1_0e-3_seed0",
    }
    # combined exp name uses tr './' '__' on 1.0e-3 → 1_0e-3
    # also try alternate sanitizations
    comb_candidates = list((ROOT / "runs" / GROUP).glob("ac_combined_*_seed0"))
    if comb_candidates:
        arms["A+C + Combined"] = comb_candidates[0].name

    rows = {}
    for label, exp in arms.items():
        rows[label] = load_run(exp)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = OUT / f"ac_latent_balls_summary_{ts}.csv"
    md_path = OUT / f"ac_latent_balls_summary_{ts}.md"
    latest_md = OUT / "latest.md"
    latest_csv = OUT / "latest.csv"
    json_path = OUT / f"ac_latent_balls_summary_{ts}.json"
    json_path.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")

    fieldnames = [
        "arm",
        "ok",
        "final_avg_return",
        "ret_100k",
        "ret_300k",
        "ret_500k",
        "ret_700k",
        "ret_1M",
        "delta_vs_ac_fixed",
        "wall_sec",
        "env_steps_per_sec",
        "trigger_rate",
        "e_trigger_rate",
        "param_trigger_rate",
        "both_trigger_rate",
        "alpha_mean",
        "alpha_median",
        "alpha_frac_lt_1",
        "overhead_ms_mean",
        "param_rel_mean",
        "exit_code",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for label, r in rows.items():
            rets = r.get("returns_at") or {}
            lat = r.get("latent") or {}
            final = r.get("final_return")
            w.writerow(
                {
                    "arm": label,
                    "ok": r.get("ok"),
                    "final_avg_return": final,
                    "ret_100k": rets.get(100_000),
                    "ret_300k": rets.get(300_000),
                    "ret_500k": rets.get(500_000),
                    "ret_700k": rets.get(700_000),
                    "ret_1M": rets.get(1_000_000, final),
                    "delta_vs_ac_fixed": (None if final is None else final - BASELINE_AC),
                    "wall_sec": r.get("wall_sec"),
                    "env_steps_per_sec": r.get("env_steps_per_sec"),
                    "trigger_rate": (lat.get("latent/constraint_triggered") or {}).get("mean"),
                    "e_trigger_rate": (lat.get("latent/e_constraint_triggered") or {}).get("mean"),
                    "param_trigger_rate": (lat.get("latent/param_constraint_triggered") or {}).get(
                        "mean"
                    ),
                    "both_trigger_rate": (lat.get("latent/both_constraints_triggered") or {}).get(
                        "mean"
                    ),
                    "alpha_mean": (lat.get("latent/alpha") or {}).get("mean"),
                    "alpha_median": (lat.get("latent/alpha") or {}).get("median"),
                    "alpha_frac_lt_1": (lat.get("latent/alpha") or {}).get("frac_lt_1"),
                    "overhead_ms_mean": (lat.get("latent/overhead_ms") or {}).get("mean"),
                    "param_rel_mean": (lat.get("latent/param_rel_norm") or {}).get("mean"),
                    "exit_code": (r.get("meta") or {}).get("exit_code"),
                }
            )

    def fmt(x, nd=1):
        if x is None:
            return "N/A"
        try:
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    lines = [
        "# A+C + Latent balls — 1M seed0 summary",
        "",
        f"Generated UTC: {ts}",
        f"Formal fixed A+C seed0 reference: **{BASELINE_AC:.1f}** (`sched_ac_fixed_1m`, same protocol).",
        "",
        "| Metric | A+C + Small | A+C + Large | A+C + Combined |",
        "|---|---:|---:|---:|",
    ]
    order = ["A+C + Small", "A+C + Large", "A+C + Combined"]

    def cell(label, key):
        r = rows[label]
        rets = r.get("returns_at") or {}
        lat = r.get("latent") or {}
        if key == "final":
            return fmt(r.get("final_return"))
        if key.startswith("ret_"):
            step = int(key.split("_")[1].replace("k", "000").replace("M", "000000"))
            if "k" in key:
                step = int(key.split("_")[1][:-1]) * 1000
            if key == "ret_1M":
                step = 1_000_000
            return fmt(rets.get(step, r.get("final_return") if step == 1_000_000 else None))
        if key == "wall":
            return fmt(r.get("wall_sec"), 0)
        if key == "sps":
            return fmt(r.get("env_steps_per_sec"), 1)
        if key == "trig":
            return fmt((lat.get("latent/constraint_triggered") or {}).get("mean"), 3)
        if key == "alpha":
            a = lat.get("latent/alpha") or {}
            return f"{fmt(a.get('mean'), 3)} / {fmt(a.get('frac_lt_1'), 3)}"
        if key == "oh":
            return fmt((lat.get("latent/overhead_ms") or {}).get("mean"), 1)
        if key == "ok":
            return str(r.get("ok"))
        return "N/A"

    # fix ret keys manually
    metrics = [
        ("Final avg_return", "final"),
        ("100k", "100k"),
        ("300k", "300k"),
        ("500k", "500k"),
        ("700k", "700k"),
        ("1M", "1M"),
        ("Wall-clock (s)", "wall"),
        ("Env steps/s", "sps"),
        ("Constraint trigger rate", "trig"),
        ("Alpha mean / frac<1", "alpha"),
        ("Overhead ms (mean)", "oh"),
        ("Complete OK", "ok"),
    ]

    def cell2(label, mkey):
        r = rows[label]
        rets = r.get("returns_at") or {}
        lat = r.get("latent") or {}
        if mkey == "final":
            return fmt(r.get("final_return"))
        if mkey in ("100k", "300k", "500k", "700k"):
            return fmt(rets.get(int(mkey[:-1]) * 1000))
        if mkey == "1M":
            return fmt(rets.get(1_000_000, r.get("final_return")))
        if mkey == "wall":
            return fmt(r.get("wall_sec"), 0)
        if mkey == "sps":
            return fmt(r.get("env_steps_per_sec"), 1)
        if mkey == "trig":
            return fmt((lat.get("latent/constraint_triggered") or {}).get("mean"), 3)
        if mkey == "alpha":
            a = lat.get("latent/alpha") or {}
            return f"{fmt(a.get('mean'), 3)} / {fmt(a.get('frac_lt_1'), 3)}"
        if mkey == "oh":
            return fmt((lat.get("latent/overhead_ms") or {}).get("mean"), 1)
        if mkey == "ok":
            return str(r.get("ok"))
        return "N/A"

    for name, key in metrics:
        lines.append(
            "| "
            + " | ".join([name] + [cell2(lab, key) for lab in order])
            + " |"
        )

    lines += [
        "",
        "## vs formal fixed A+C (15323.5)",
        "",
    ]
    for lab in order:
        r = rows[lab]
        fr = r.get("final_return")
        if fr is None:
            lines.append(f"- {lab}: incomplete")
        else:
            d = fr - BASELINE_AC
            lines.append(f"- {lab}: {fr:.1f} (Δ {d:+.1f}, {100*d/BASELINE_AC:+.2f}%) ok={r.get('ok')}")

    lines += [
        "",
        "## Notes (facts vs hypotheses)",
        "",
        "- **Fact**: protocol matched formal A+C (batch 512, cpu buffer, amp/compile off, Delay=0).",
        "- **Fact**: Combined uses ρ_out=5e-5 + ρ_param=1e-3 (see rho_param_calibration.json).",
        "- Interpret trigger rates / Combined value only for runs with ok=True.",
        "",
        f"CSV: `{csv_path}`",
        f"JSON: `{json_path}`",
    ]
    md = "\n".join(lines) + "\n"
    md_path.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    latest_csv.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(md)
    print("wrote", md_path, csv_path)


if __name__ == "__main__":
    main()

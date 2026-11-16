#!/usr/bin/env python3
"""Pick best KL-improvement method (seed0) and summarize its 3-seed results vs refs."""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
AC_REF_SEED0 = 15323.5
KL_REF_SEED0 = 15422.5
SCREEN_METHODS = ("kl_adaptive", "kl_backtrack", "kl_robust", "kl_hybrid")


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


def _final_return(group: Path, exp: str) -> float | None:
    d = group / exp
    if not d.exists():
        return None
    evs = sorted(d.rglob("events.out.tfevents*"), key=lambda p: p.stat().st_mtime)
    if not evs:
        return None
    ea = EventAccumulator(str(evs[-1].parent), size_guidance={"scalars": 0})
    ea.Reload()
    if "avg_return" not in ea.Tags().get("scalars", []):
        return None
    xs = ea.Scalars("avg_return")
    return float(xs[-1].value) if xs else None


def pick_best(group: Path, seed: int = 0) -> dict:
    """Pick screen winner for multi-seed.

    Rule: if any improvement method beats Original KL seed0 (15422.5), take the
    best of those; otherwise fall back to original ``kl`` for the 3-seed run.
    """
    rows = []
    for m in SCREEN_METHODS:
        exp = f"actor_opt_{m}_seed{seed}"
        meta = _meta(group, exp)
        fr = _final_return(group, exp) if meta.get("exit_code") == "0" else None
        rows.append({"method": m, "final_return": fr, "ok": meta.get("exit_code") == "0"})
    ok = [r for r in rows if r["ok"] and isinstance(r["final_return"], float)]
    if not ok:
        raise SystemExit("No successful screen methods to pick from")
    screen_best = max(ok, key=lambda r: r["final_return"])
    beat_kl = [r for r in ok if r["final_return"] > KL_REF_SEED0]
    if beat_kl:
        best = max(beat_kl, key=lambda r: r["final_return"])
        fallback = False
        reason = f"beat Original KL ({KL_REF_SEED0})"
    else:
        # No improvement exceeds original KL → multi-seed original kl instead
        best = {
            "method": "kl",
            "final_return": KL_REF_SEED0,
            "ok": True,
        }
        fallback = True
        reason = (
            f"no screen method > Original KL ({KL_REF_SEED0}); "
            f"screen_best was {screen_best['method']}={screen_best['final_return']:.1f}"
        )
    return {
        "best": best,
        "screen": rows,
        "screen_best": screen_best,
        "fallback_to_original_kl": fallback,
        "reason": reason,
    }


def summarize_multiseed(group: Path, method: str, seeds: list[int]) -> dict:
    per = []
    for s in seeds:
        exp = f"actor_opt_{method}_seed{s}"
        meta = _meta(group, exp)
        fr = _final_return(group, exp) if meta.get("exit_code") == "0" else None
        per.append({"seed": s, "final_return": fr, "ok": meta.get("exit_code") == "0", "meta": meta})
    vals = [p["final_return"] for p in per if isinstance(p["final_return"], float)]
    out = {"method": method, "seeds": per}
    if vals:
        out["mean"] = float(statistics.mean(vals))
        out["std"] = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
        out["n"] = len(vals)
    return out


def write_report(group: Path, pick: dict, multi: dict, ac_seeds: dict | None = None) -> Path:
    summary = group / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    best = pick["best"]["method"]
    fr_best = pick["best"].get("final_return")
    fr_best_s = f"{fr_best:.1f}" if isinstance(fr_best, float) else "—"
    md = [
        f"# KL best multi-seed vs prior refs\n",
        f"Generated UTC: {stamp}",
        f"Multi-seed method: **{best}** (ref return {fr_best_s})",
        f"Selection rule: only promote a screen method if Final Return > Original KL "
        f"({KL_REF_SEED0}); otherwise run original `kl` for 3 seeds.",
        f"Reason: {pick.get('reason', 'n/a')}",
        f"Fallback to original KL: **{pick.get('fallback_to_original_kl', False)}**\n",
        "## Screen (seed0)\n",
        "| Method | Final Return | OK |",
        "|---|---:|:---:|",
        f"| A+C seed0 | {AC_REF_SEED0:.1f} | ref |",
        f"| Original KL seed0 | {KL_REF_SEED0:.1f} | ref |",
    ]
    for r in pick["screen"]:
        fr = r["final_return"]
        fr_s = f"{fr:.1f}" if isinstance(fr, float) else "—"
        md.append(f"| {r['method']} | {fr_s} | {'yes' if r['ok'] else 'no'} |")

    md.append(f"\n## Multi-seed: `{best}`\n")
    md.append("| Seed | Final Return | OK |")
    md.append("|---:|---:|:---:|")
    for p in multi["seeds"]:
        fr = p["final_return"]
        fr_s = f"{fr:.1f}" if isinstance(fr, float) else "—"
        md.append(f"| {p['seed']} | {fr_s} | {'yes' if p['ok'] else 'no'} |")
    if "mean" in multi:
        md.append(
            f"\n- mean±std: **{multi['mean']:.1f} ± {multi['std']:.1f}** (n={multi['n']})"
        )
        md.append(f"- vs A+C seed0 ({AC_REF_SEED0}): {multi['mean'] - AC_REF_SEED0:+.1f}")
        md.append(f"- vs Original KL seed0 ({KL_REF_SEED0}): {multi['mean'] - KL_REF_SEED0:+.1f}")

    if ac_seeds:
        md.append("\n## Formal A+C multi-seed (historical)\n")
        md.append("| Seed | Final Return |")
        md.append("|---:|---:|")
        for s, v in sorted(ac_seeds.items()):
            md.append(f"| {s} | {v:.1f} |")
        ac_vals = list(ac_seeds.values())
        if ac_vals:
            ac_mean = statistics.mean(ac_vals)
            ac_std = statistics.stdev(ac_vals) if len(ac_vals) > 1 else 0.0
            md.append(f"\n- A+C mean±std: **{ac_mean:.1f} ± {ac_std:.1f}**")
            if "mean" in multi:
                md.append(f"- Best method mean − A+C mean: {multi['mean'] - ac_mean:+.1f}")

    text = "\n".join(md) + "\n"
    path = summary / "kl_best_multiseed_summary.md"
    path.write_text(text)
    (summary / f"kl_best_multiseed_summary_{stamp}.md").write_text(text)
    (summary / "kl_best_multiseed_data.json").write_text(
        json.dumps({"pick": pick, "multi": multi, "ac_seeds": ac_seeds}, indent=2) + "\n"
    )
    print(text)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="sched_actor_opt_1m")
    ap.add_argument("--pick-only", action="store_true")
    ap.add_argument("--method", default=None)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    group = ROOT / "runs" / args.group
    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]

    if args.pick_only:
        pick = pick_best(group, 0)
        out = group / "summary" / "kl_best_method.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(pick, indent=2) + "\n")
        print(pick["best"]["method"])
        return

    pick = pick_best(group, 0) if args.method is None else {
        "best": {"method": args.method, "final_return": _final_return(group, f"actor_opt_{args.method}_seed0")},
        "screen": [],
    }
    method = pick["best"]["method"] if args.method is None else args.method
    # refresh screen always for report
    pick = pick_best(group, 0)
    if args.method:
        method = args.method
    else:
        method = pick["best"]["method"]

    multi = summarize_multiseed(group, method, seeds)

    ac_seeds = {}
    ac_root = ROOT / "runs" / "sched_ac_fixed_1m"
    for s in seeds:
        fr = _final_return(ac_root, f"ac_fixed_beta02_seed{s}")
        if fr is not None:
            ac_seeds[s] = fr

    write_report(group, pick, multi, ac_seeds or None)


if __name__ == "__main__":
    main()

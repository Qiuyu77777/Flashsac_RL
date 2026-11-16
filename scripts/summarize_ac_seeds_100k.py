#!/usr/bin/env python3
"""Post-hoc summary for sched_ac_seeds_100k (run AFTER training)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path("/data/jhy2/FlashSAC")
GROUP = "sched_ac_seeds_100k"
ARMS = (
    ("baseline", "ac100k_baseline_seed{seed}"),
    ("a_only", "ac100k_a_only_seed{seed}"),
    ("ac", "ac100k_ac_beta02_seed{seed}"),
)


def _latest(exp: str) -> Path | None:
    root = ROOT / "runs" / GROUP / exp
    if not root.exists():
        return None
    cands = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def _load(run_dir: Path) -> dict:
    ea = EventAccumulator(str(next(run_dir.rglob("events*")).parent), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    out: dict = {"run_dir": str(run_dir)}
    if "avg_return" in tags:
        rets = np.array([(s.step, s.value) for s in ea.Scalars("avg_return")])
        out["curve"] = [(int(s), float(v)) for s, v in rets]
        out["final"] = float(rets[-1, 1])
        last3 = rets[-3:, 1] if len(rets) >= 3 else rets[:, 1]
        out["last3_mean"] = float(last3.mean())
        out["last3_std"] = float(last3.std(ddof=0))
    for t in (
        "schedule/fresh_ratio",
        "schedule/stale_ratio",
        "schedule/mean_age",
        "schedule/fresh_fill_count",
        "schedule/stale_fill_count",
        "schedule/target_fresh_ratio",
        "schedule/c_age_enabled",
        "schedule/age_beta",
    ):
        if t not in tags:
            out[t] = "N/A"
            continue
        v = np.array([s.value for s in ea.Scalars(t)])
        out[t] = {"mean": float(v.mean()), "last": float(v[-1])}
    return out


def main() -> None:
    table: dict[str, dict[int, dict]] = {arm: {} for arm, _ in ARMS}
    for arm, tmpl in ARMS:
        for seed in (0, 1, 2):
            d = _latest(tmpl.format(seed=seed))
            if d is None:
                print(f"MISSING {arm} seed{seed}")
                continue
            table[arm][seed] = _load(d)

    print("=== Final avg_return by seed × arm ===")
    print(f"{'seed':>4} {'baseline':>10} {'a_only':>10} {'ac':>10} {'ac-base':>10} {'a-base':>10}")
    for seed in (0, 1, 2):
        vals = {}
        for arm, _ in ARMS:
            vals[arm] = table[arm].get(seed, {}).get("final")
        if vals["baseline"] is None:
            print(f"{seed:>4} incomplete")
            continue
        ac_d = None if vals["ac"] is None else vals["ac"] - vals["baseline"]
        a_d = None if vals["a_only"] is None else vals["a_only"] - vals["baseline"]
        def fmt(x):
            return f"{x:10.1f}" if x is not None else f"{'N/A':>10}"
        print(
            f"{seed:>4} {fmt(vals['baseline'])} {fmt(vals['a_only'])} {fmt(vals['ac'])} "
            f"{fmt(ac_d)} {fmt(a_d)}"
        )
        for arm in ("baseline", "a_only", "ac"):
            r = table[arm].get(seed)
            if not r:
                continue
            print(
                f"      {arm}: last3={r.get('last3_mean'):.1f}±{r.get('last3_std'):.1f}  "
                f"fresh={r.get('schedule/fresh_ratio')} mean_age={r.get('schedule/mean_age')} "
                f"fill_f/s={r.get('schedule/fresh_fill_count')}/{r.get('schedule/stale_fill_count')}"
            )
            print(f"        {r['run_dir']}")

    print("\n=== Across seeds (completed arms only) ===")
    for arm, _ in ARMS:
        finals = [table[arm][s]["final"] for s in (0, 1, 2) if s in table[arm] and "final" in table[arm][s]]
        if len(finals) < 2:
            print(f"{arm}: need ≥2 seeds, have {len(finals)}")
            continue
        a = np.array(finals)
        std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
        print(f"{arm}: n={len(a)} mean={a.mean():.1f} ± {std:.1f}  values={[round(x,1) for x in finals]}")

    if all(s in table["baseline"] and s in table["ac"] for s in (0, 1, 2)):
        deltas = np.array([table["ac"][s]["final"] - table["baseline"][s]["final"] for s in (0, 1, 2)])
        print(f"\nPaired (ac - baseline): {np.round(deltas,1).tolist()}  meanΔ={deltas.mean():.1f}")
    print("\nInspect full avg_return curves in TB; do not rely on final alone.")


if __name__ == "__main__":
    main()

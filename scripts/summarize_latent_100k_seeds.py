#!/usr/bin/env python3
"""Post-hoc summary for sched_latent_100k_seeds (run AFTER training).

Builds the paired Base vs Constraint table + curve notes.
Does not start training. Safe to run on partial results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path("/data/jhy2/FlashSAC")
GROUP = "sched_latent_100k_seeds"
# Optional reference for skipped seed0 re-run
REF_SEED0 = {
    "base": ROOT
    / "runs/sched_latent_100k/s100k_ac_beta02_seed0/HalfCheetah-v4_seed0_1020_204422",
    "constraint": ROOT
    / "runs/sched_latent_100k/s100k_constraint_rho5e-5_seed0/HalfCheetah-v4_seed0_1020_210854",
}


def _latest_run_dir(exp_name: str) -> Path | None:
    root = ROOT / "runs" / GROUP / exp_name
    if not root.exists():
        return None
    cands = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def _load(run_dir: Path) -> dict:
    ev = next(run_dir.rglob("events*"))
    ea = EventAccumulator(str(ev.parent), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]

    def ser(t):
        if t not in tags:
            return None
        return np.array([(s.step, s.value) for s in ea.Scalars(t)])

    rets = ser("avg_return")
    out: dict = {"run_dir": str(run_dir), "curve": None, "final": None, "last3_mean": None, "last3_std": None}
    if rets is not None and len(rets):
        out["curve"] = [(int(s), float(v)) for s, v in rets]
        vals = rets[:, 1]
        out["final"] = float(vals[-1])
        last3 = vals[-3:] if len(vals) >= 3 else vals
        out["last3_mean"] = float(last3.mean())
        out["last3_std"] = float(last3.std(ddof=0))
    for t in (
        "latent/constraint_triggered",
        "latent/alpha",
        "latent/update_skipped",
        "latent/delta_e_full",
        "latent/z_var",
        "latent/overhead_ms",
    ):
        xs = ser(t)
        if xs is None:
            out[t] = "N/A"
            continue
        v = xs[:, 1]
        d = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
        if "delta_e" in t:
            d["p90"] = float(np.percentile(v, 90))
            d["p99"] = float(np.percentile(v, 99))
        if t == "latent/alpha":
            d["alpha_min_window"] = float(v.min())  # min of logged window means, not true per-step min
        out[t] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-ref-seed0", action="store_true", help="Use sched_latent_100k seed0 refs if missing")
    args = ap.parse_args()

    rows = []
    for seed in (0, 1, 2):
        base_exp = f"s100k_seeds_base_seed{seed}"
        con_exp = f"s100k_seeds_constraint_rho5e-5_seed{seed}"
        bdir = _latest_run_dir(base_exp)
        cdir = _latest_run_dir(con_exp)
        src = "seeds_group"
        if seed == 0 and args.include_ref_seed0:
            if bdir is None:
                bdir = REF_SEED0["base"]
                src = "ref_sched_latent_100k"
            if cdir is None:
                cdir = REF_SEED0["constraint"]
                src = "ref_sched_latent_100k"
        if bdir is None or cdir is None or not Path(bdir).exists() or not Path(cdir).exists():
            print(f"seed{seed}: INCOMPLETE base={bdir} con={cdir}")
            continue
        b = _load(Path(bdir))
        c = _load(Path(cdir))
        abs_d = c["final"] - b["final"] if b["final"] is not None and c["final"] is not None else None
        rel = (abs_d / abs(b["final"]) * 100.0) if abs_d is not None and b["final"] else None
        rows.append((seed, b, c, abs_d, rel, src))

    print("=== Paired final returns ===")
    print(f"{'seed':>4} {'base':>10} {'constraint':>10} {'absΔ':>10} {'rel%':>8} {'src':>22}")
    bases, cons = [], []
    for seed, b, c, abs_d, rel, src in rows:
        print(
            f"{seed:>4} {b['final']:10.1f} {c['final']:10.1f} {abs_d:10.1f} {rel:7.1f}% {src:>22}"
        )
        bases.append(b["final"])
        cons.append(c["final"])
        print(f"      base_last3={b['last3_mean']:.1f}±{b['last3_std']:.1f}  "
              f"con_last3={c['last3_mean']:.1f}±{c['last3_std']:.1f}")
        print(f"      base_run={b['run_dir']}")
        print(f"      con_run ={c['run_dir']}")
        trig = c["latent/constraint_triggered"]
        alpha = c["latent/alpha"]
        skip = c["latent/update_skipped"]
        de = c["latent/delta_e_full"]
        zv = c["latent/z_var"]
        trig_s = "N/A" if trig == "N/A" else f"mean={trig['mean']:.3f}"
        alpha_s = (
            "N/A"
            if alpha == "N/A"
            else f"mean={alpha['mean']:.3f} min_win={alpha['alpha_min_window']:.3f}"
        )
        skip_s = "N/A" if skip == "N/A" else f"mean={skip['mean']:.4f}"
        zv_s = "N/A" if zv == "N/A" else f"mean={zv['mean']:.4f}"
        print(f"      constraint: trigger={trig_s} alpha={alpha_s} skip={skip_s}")
        if de != "N/A":
            print(f"      delta_e_full: mean={de['mean']:.3e} p90={de['p90']:.3e} p99={de['p99']:.3e}")
        print(f"      z_var={zv_s}  base_constraint_metrics=N/A")

    if len(bases) >= 2:
        b_a, c_a = np.array(bases), np.array(cons)
        print("\n=== Across seeds ===")
        print(f"Base mean±std:       {b_a.mean():.1f} ± {b_a.std(ddof=1) if len(b_a)>1 else 0:.1f}")
        print(f"Constraint mean±std: {c_a.mean():.1f} ± {c_a.std(ddof=1) if len(c_a)>1 else 0:.1f}")
        print(f"Mean absΔ:           {(c_a-b_a).mean():.1f}")
    else:
        print("\n(Need ≥2 completed seed pairs for mean±std.)")

    print("\nCurves: inspect avg_return in each run_dir (do not rely on final alone).")


if __name__ == "__main__":
    main()

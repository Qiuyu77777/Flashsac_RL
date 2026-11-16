#!/usr/bin/env python3
"""Dry-run config verification for sched_latent_100k_seeds (no training)."""
from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import OmegaConf
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

ROOT = Path("/data/jhy2/FlashSAC")
GROUP = "sched_latent_100k_seeds"
RHO = "5e-5"
STEPS = 100_000


def compose(seed: int, pred: bool, constraint: bool, rho: str | None, exp: str, group: str = GROUP):
    OmegaConf.register_new_resolver("eval", lambda s: eval(s), replace=True)
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    ov = [
        f"group_name={group}",
        f"seed={seed}",
        "env=mujoco",
        "env.env_name=HalfCheetah-v4",
        f"num_env_steps={STEPS}",
        "num_train_envs=1",
        "num_eval_envs=1",
        "num_record_envs=1",
        "num_eval_episodes=50",
        "num_record_episodes=1",
        "agent=flashSAC",
        "agent.buffer_max_length=1_000_000",
        "agent.buffer_min_length=10_000",
        "agent.buffer_device_type=cpu",
        "agent.sample_batch_size=512",
        "agent.use_amp=false",
        "agent.use_compile=false",
        "updates_per_interaction_step=1",
        "agent.asymmetric_observation=false",
        "gamma=0.99",
        "n_step=1",
        "agent.enable_fresh_stale_mixing=true",
        "agent.fresh_data_ratio=0.3",
        "agent.fresh_data_window=10000",
        "agent.partition_fallback=fill_from_other",
        "agent.enable_age_weighted_sampling=true",
        "agent.age_decay_mode=exponential",
        "agent.age_scale=100000",
        "agent.age_decay_beta=0.2",
        "agent.uniform_mix=0.1",
        "agent.latent_monitor_size=256",
        f"exp_name={exp}",
        f"agent.enable_latent_predictor={str(pred).lower()}",
        f"agent.enable_latent_constraint={str(constraint).lower()}",
    ]
    if rho is not None:
        ov.append(f"agent.latent_rho_out={rho}")
    with hydra.initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = hydra.compose(config_name="flashSAC_base", overrides=ov)
        OmegaConf.resolve(cfg)
    return cfg


def diff(a, b, prefix: str = ""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                out.append(f"{p}: MISSING vs {b[k]!r}")
            elif k not in b:
                out.append(f"{p}: {a[k]!r} vs MISSING")
            else:
                out.extend(diff(a[k], b[k], p))
    elif a != b:
        out.append(f"{prefix}: {a!r} vs {b!r}")
    return out


def main() -> None:
    print("=== Seeding path (train.py) ===")
    print("  random.seed(cfg.seed)")
    print("  np.random.seed(cfg.seed)")
    print("  torch.manual_seed(cfg.seed)")
    print("  torch.cuda.manual_seed_all(cfg.seed) if CUDA")
    print("  Note: cudnn.benchmark=True / TF32 on — GPU nondeterminism possible across runs.")

    print("\n=== Per-seed Base vs Constraint diffs (seed=1 example) ===")
    b = compose(1, False, False, None, "s100k_seeds_base_seed1")
    c = compose(1, True, True, RHO, "s100k_seeds_constraint_rho5e-5_seed1")
    d1 = OmegaConf.to_container(b, resolve=True)
    d2 = OmegaConf.to_container(c, resolve=True)
    diffs = diff(d1, d2)
    for line in diffs:
        print(" ", line)
    allowed = {
        "agent.enable_latent_predictor",
        "agent.enable_latent_constraint",
        "agent.latent_rho_out",
        "exp_name",
        "save_path",
        "seed",  # same seed actually
    }
    bad = [
        x
        for x in diffs
        if x.split(":")[0].strip()
        not in (
            "agent.enable_latent_predictor",
            "agent.enable_latent_constraint",
            "agent.latent_rho_out",
            "exp_name",
            "save_path",
        )
    ]
    print("Unexpected:", bad)
    assert not bad

    print("\n=== Cross-seed Base: only seed/exp_name/save_path should differ ===")
    b0 = compose(0, False, False, None, "s100k_seeds_base_seed0")
    b2 = compose(2, False, False, None, "s100k_seeds_base_seed2")
    d0 = OmegaConf.to_container(b0, resolve=True)
    d2b = OmegaConf.to_container(b2, resolve=True)
    xd = diff(d0, d2b)
    for line in xd:
        print(" ", line)
    allowed_cross = ("seed", "exp_name", "save_path", "agent.seed", "env.seed")
    bad2 = [x for x in xd if x.split(":")[0].strip() not in allowed_cross]
    print("Unexpected:", bad2)
    assert not bad2

    print("\n=== Resume / overwrite safety ===")
    for seed in (0, 1, 2):
        bb = compose(seed, False, False, None, f"s100k_seeds_base_seed{seed}")
        cc = compose(seed, True, True, RHO, f"s100k_seeds_constraint_rho5e-5_seed{seed}")
        assert bb.agent_load_path is None and cc.agent_load_path is None
        assert bb.buffer_load_path is None and cc.buffer_load_path is None
        assert GROUP in bb.save_path and "sched_latent_50k" not in bb.save_path
        assert "sched_latent_100k/" not in bb.save_path.replace(GROUP, "")  # group is 100k_seeds
        assert bb.save_path != cc.save_path
        print(f"  seed{seed} save_path OK")
        print(f"    {bb.save_path}")
        print(f"    {cc.save_path}")

    print("\n=== Match vs completed sched_latent_100k seed0 (algorithm knobs) ===")
    # Point to later timestamps (canonical from last successful confirm run)
    ref_base = ROOT / "runs/sched_latent_100k/s100k_ac_beta02_seed0/HalfCheetah-v4_seed0_1020_204422"
    ref_con = (
        ROOT / "runs/sched_latent_100k/s100k_constraint_rho5e-5_seed0/HalfCheetah-v4_seed0_1020_210854"
    )
    print(f"  ref base events: {ref_base.exists()} {ref_base}")
    print(f"  ref con  events: {ref_con.exists()} {ref_con}")
    print(
        """
  Config knobs: MATCH (verified separately).
  Code version: NOT embedded in TB → CANNOT certify identical git tree.
  Duplicate seed0 runs exist under sched_latent_100k (two timestamps each).
  Decision: DEFAULT RERUN_SEED0=1 (re-run seed0 into sched_latent_100k_seeds).
  If RERUN_SEED0=0, summary may cite ref timestamps above as seed0 reference (risk).
"""
    )

    print("=== Logging (unchanged; Base latent = N/A by absence) ===")
    print("  eval: avg_return @ every 10000 steps, 50 episodes")
    print("  train averages: latent/* when constraint on; absent for base")
    print("  missing without new code: per-eval P90/P99, alpha_min, steps/s scalar")
    print("\ndry_run OK — ready when you request training.")


if __name__ == "__main__":
    main()

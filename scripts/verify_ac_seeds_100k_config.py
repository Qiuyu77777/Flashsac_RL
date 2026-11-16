#!/usr/bin/env python3
"""Dry-run config check for sched_ac_seeds_100k (no training)."""
from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import OmegaConf

ROOT = Path("/data/jhy2/FlashSAC")
GROUP = "sched_ac_seeds_100k"
STEPS = 100_000


def compose(seed: int, exp: str, a: bool, c: bool, beta: float = 0.2):
    OmegaConf.register_new_resolver("eval", lambda s: eval(s), replace=True)
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    ov = [
        f"group_name={GROUP}",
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
        "agent.enable_latent_predictor=false",
        "agent.enable_latent_constraint=false",
        f"agent.enable_fresh_stale_mixing={str(a).lower()}",
        f"agent.enable_age_weighted_sampling={str(c).lower()}",
        "agent.fresh_data_ratio=0.3",
        "agent.fresh_data_window=10000",
        "agent.partition_fallback=fill_from_other",
        "agent.age_decay_mode=exponential",
        "agent.age_scale=100000",
        f"agent.age_decay_beta={beta}",
        "agent.uniform_mix=0.1",
        f"exp_name={exp}",
    ]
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
    base = compose(0, "ac100k_baseline_seed0", False, False)
    a_only = compose(0, "ac100k_a_only_seed0", True, False)
    ac = compose(0, "ac100k_ac_beta02_seed0", True, True, 0.2)

    print("=== A+C schedule knobs (resolved) ===")
    for label, cfg in [("baseline", base), ("a_only", a_only), ("ac", ac)]:
        ag = cfg.agent
        print(
            f" {label}: A={ag.enable_fresh_stale_mixing} C={ag.enable_age_weighted_sampling}"
            f" fresh_ratio={ag.fresh_data_ratio} window={ag.fresh_data_window}"
            f" fallback={ag.partition_fallback} beta={ag.age_decay_beta}"
            f" age_scale={ag.age_scale} uniform_mix={ag.uniform_mix}"
            f" latent_pred={ag.enable_latent_predictor} latent_con={ag.enable_latent_constraint}"
        )

    print("\n=== baseline vs ac (full diffs) ===")
    d1 = OmegaConf.to_container(base, resolve=True)
    d2 = OmegaConf.to_container(ac, resolve=True)
    diffs = diff(d1, d2)
    for line in diffs:
        print(" ", line)
    allowed = {
        "agent.enable_fresh_stale_mixing",
        "agent.enable_age_weighted_sampling",
        "exp_name",
        "save_path",
        # age_* still present on baseline YAML even when C off — may appear if defaults differ
        "agent.age_decay_beta",  # same 0.2 both; should not differ
    }
    bad = [
        x
        for x in diffs
        if x.split(":")[0].strip()
        not in (
            "agent.enable_fresh_stale_mixing",
            "agent.enable_age_weighted_sampling",
            "exp_name",
            "save_path",
        )
    ]
    print("Unexpected:", bad)
    assert not bad, bad

    print("\n=== baseline vs a_only ===")
    da = diff(d1, OmegaConf.to_container(a_only, resolve=True))
    for line in da:
        print(" ", line)
    bad_a = [
        x
        for x in da
        if x.split(":")[0].strip()
        not in (
            "agent.enable_fresh_stale_mixing",
            "exp_name",
            "save_path",
        )
    ]
    print("Unexpected:", bad_a)
    assert not bad_a

    print("\n=== a_only vs ac ===")
    dac = diff(
        OmegaConf.to_container(a_only, resolve=True),
        OmegaConf.to_container(ac, resolve=True),
    )
    for line in dac:
        print(" ", line)
    bad_ac = [
        x
        for x in dac
        if x.split(":")[0].strip()
        not in (
            "agent.enable_age_weighted_sampling",
            "exp_name",
            "save_path",
        )
    ]
    print("Unexpected:", bad_ac)
    assert not bad_ac

    print("\n=== Eval / buffer / resume (must match across arms) ===")
    for cfg in (base, a_only, ac):
        assert cfg.num_env_steps == STEPS
        assert cfg.num_eval_episodes == 50
        assert cfg.evaluation_per_interaction_step == 10000
        assert cfg.logging_per_interaction_step == 1000
        assert cfg.agent_load_path is None and cfg.buffer_load_path is None
        assert cfg.agent.sample_batch_size == 512
        assert cfg.agent.buffer_min_length == 10000
        assert cfg.agent.enable_latent_predictor is False
        assert cfg.agent.enable_latent_constraint is False
        assert GROUP in cfg.save_path
        assert "sched_latent" not in cfg.save_path
    print("  OK")

    print("\n=== Cross-seed ac: only seed/exp/save/agent.seed/env.seed ===")
    ac0 = compose(0, "ac100k_ac_beta02_seed0", True, True)
    ac2 = compose(2, "ac100k_ac_beta02_seed2", True, True)
    xd = diff(
        OmegaConf.to_container(ac0, resolve=True),
        OmegaConf.to_container(ac2, resolve=True),
    )
    for line in xd:
        print(" ", line)
    bad_x = [
        x
        for x in xd
        if x.split(":")[0].strip()
        not in ("seed", "exp_name", "save_path", "agent.seed", "env.seed")
    ]
    assert not bad_x, bad_x

    print(
        """
=== A+C runtime diagnostics (logged when sampler enabled) ===
  schedule/target_fresh_ratio   (config target, 0.3)
  schedule/fresh_ratio, stale_ratio
  schedule/fresh_count, stale_count
  schedule/mean_age, fresh_mean_age, stale_mean_age  (when A path sets them)
  schedule/fresh_fill_count, stale_fill_count  (partition_fallback usage)
  schedule/unique_frac, schedule/c_age_enabled, schedule/age_beta
  Baseline (A=C=off): ScheduledSampler.enabled=False → these keys ABSENT (=N/A)

=== Decision notes ===
  Original FlashSAC = explicit A=false C=false (YAML default currently has A+C true).
  Fallback policy = fill_from_other (matches prior A+C scripts).
  No 1M, no latent changes, no overwrite of sched_latent_*.
"""
    )
    print("dry_run OK — wait for confirmation before training.")


if __name__ == "__main__":
    main()

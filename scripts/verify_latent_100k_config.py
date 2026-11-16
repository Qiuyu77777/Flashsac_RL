#!/usr/bin/env python3
"""Dry-run config check for sched_latent_100k (no training, no writes).

Compares resolved Hydra configs for Base vs Constraint ρ=5e-5 against the
overrides used by sched_latent_50k (and, if present, TB-stored 50k configs).
"""
from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import OmegaConf
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

ROOT = Path("/data/jhy2/FlashSAC")


def _compose(steps: int, group: str, exp_name: str, pred: bool, constraint: bool, rho: str | None):
    OmegaConf.register_new_resolver("eval", lambda s: eval(s), replace=True)
    overrides = [
        f"group_name={group}",
        "seed=0",
        "env=mujoco",
        "env.env_name=HalfCheetah-v4",
        f"num_env_steps={steps}",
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
        f"exp_name={exp_name}",
        f"agent.enable_latent_predictor={str(pred).lower()}",
        f"agent.enable_latent_constraint={str(constraint).lower()}",
    ]
    if rho is not None:
        overrides.append(f"agent.latent_rho_out={rho}")
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    with hydra.initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = hydra.compose(config_name="flashSAC_base", overrides=overrides)
        OmegaConf.resolve(cfg)
    return cfg


def _tb_excerpt(run_dir: Path) -> str:
    evs = list(run_dir.rglob("events*"))
    if not evs:
        return "(no events)"
    for e in EventFileLoader(str(evs[0])).Load():
        for v in e.summary.value:
            if v.tag == "config/text_summary" and v.HasField("tensor"):
                txt = v.tensor.string_val[0].decode()
                keys = (
                    "group_name",
                    "exp_name",
                    "num_env_steps",
                    "evaluation_per",
                    "logging_per",
                    "buffer_min",
                    "sample_batch",
                    "use_amp",
                    "use_compile",
                    "age_decay_beta",
                    "enable_latent",
                    "latent_rho",
                    "fresh_data",
                    "agent_load",
                    "buffer_load",
                )
                lines = [ln for ln in txt.splitlines() if any(k in ln for k in keys)]
                return "\n".join(lines[:50])
    return "(config text not found)"


def _diff(a, b, prefix: str = ""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                out.append(f"{p}: MISSING vs {b[k]!r}")
            elif k not in b:
                out.append(f"{p}: {a[k]!r} vs MISSING")
            else:
                out.extend(_diff(a[k], b[k], p))
    elif a != b:
        out.append(f"{prefix}: {a!r} vs {b!r}")
    return out


def main() -> None:
    base = _compose(100_000, "sched_latent_100k", "s100k_ac_beta02_seed0", False, False, None)
    constr = _compose(
        100_000, "sched_latent_100k", "s100k_constraint_rho5e-5_seed0", True, True, "5e-5"
    )
    base50 = _compose(50_000, "sched_latent_50k", "s50k_ac_beta02_seed0", False, False, None)
    constr50 = _compose(
        50_000, "sched_latent_50k", "s50k_constraint_rho5e-5_seed0", True, True, "5e-5"
    )

    print("=== 100k Base vs Constraint (full resolved diffs) ===")
    d1 = OmegaConf.to_container(base, resolve=True)
    d2 = OmegaConf.to_container(constr, resolve=True)
    diffs = _diff(d1, d2)
    for line in diffs:
        print(" ", line)
    assert diffs, "expected some diffs"
    allowed_suffixes = (
        "enable_latent_predictor",
        "enable_latent_constraint",
        "latent_rho_out",
        "exp_name",
        "save_path",
        "group_name",  # same group actually
    )
    unexpected = [
        x
        for x in diffs
        if not any(s in x for s in allowed_suffixes)
        and "group_name" not in x  # identical
    ]
    # filter: group_name should be equal — if in diffs it's a problem
    bad = [x for x in diffs if not any(s in x.split(":")[0] for s in (
        "agent.enable_latent_predictor",
        "agent.enable_latent_constraint",
        "agent.latent_rho_out",
        "exp_name",
        "save_path",
    ))]
    print("\nUnexpected diffs (should be empty):", bad)

    print("\n=== Resume / overwrite safety ===")
    print(" agent_load_path:", base.agent_load_path, constr.agent_load_path)
    print(" buffer_load_path:", base.buffer_load_path, constr.buffer_load_path)
    print(" save_path base:", base.save_path)
    print(" save_path constr:", constr.save_path)
    assert base.agent_load_path is None and constr.agent_load_path is None
    assert base.buffer_load_path is None and constr.buffer_load_path is None
    assert "sched_latent_100k" in base.save_path and "sched_latent_50k" not in base.save_path
    assert base.save_path != constr.save_path

    print("\n=== Schedule (scales with STEPS like 50k formula) ===")
    for label, cfg in [("50k_base", base50), ("100k_base", base)]:
        print(
            f" {label}: steps={cfg.num_env_steps} eval_every={cfg.evaluation_per_interaction_step}"
            f" log_every={cfg.logging_per_interaction_step}"
            f" ckpt_every={cfg.save_checkpoint_per_interaction_step}"
            f" eval_eps={cfg.num_eval_episodes} updates/step={cfg.updates_per_interaction_step}"
        )

    print("\n=== Agent knobs shared with 50k (must match) ===")
    share = [
        "sample_batch_size",
        "buffer_max_length",
        "buffer_min_length",
        "buffer_device_type",
        "use_amp",
        "use_compile",
        "age_decay_beta",
        "fresh_data_ratio",
        "fresh_data_window",
        "uniform_mix",
        "latent_monitor_size",
        "actor_update_period",
    ]
    for k in share:
        v100, v50 = base.agent.get(k), base50.agent.get(k)
        ok = v100 == v50
        print(f"  {k}: 100k={v100} 50k={v50} {'OK' if ok else 'MISMATCH'}")
        assert ok, k

    print("\n=== TB excerpts from completed 50k (ground truth) ===")
    for name in ("s50k_ac_beta02_seed0", "s50k_constraint_rho5e-5_seed0"):
        p = ROOT / "runs" / "sched_latent_50k" / name
        print(f"\n-- {name} --")
        print(_tb_excerpt(p) if p.exists() else "(missing run dir)")

    print("\n=== Logging capability (current code; no math changes) ===")
    print(
        """
  Available today:
    - eval: avg_return, avg_length, ... at evaluation_per_interaction_step
    - train window averages (logging_per): latent/delta_e_full, latent/alpha,
      latent/constraint_triggered, latent/update_skipped, latent/z_var,
      latent/param_delta_norm[_applied], latent/overhead_ms, latent/e_old, ...
    - Base: latent/* keys are ABSENT (not written as 0) — treat as N/A when summarizing
  NOT available without new logging code:
    - per-eval-cycle alpha_min, delta_e_full P90/P99 (only AverageMeter means exist)
    - dedicated env steps/sec scalar (infer from tqdm / wall time)
    - separate actor/critic vs constraint timers beyond latent/overhead_ms
"""
    )
    print("dry_run OK — configs safe to launch when you request training.")


if __name__ == "__main__":
    main()

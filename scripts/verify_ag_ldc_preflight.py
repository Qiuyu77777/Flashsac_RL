#!/usr/bin/env python3
"""Non-training preflight for AG-LDC: config parse, module init, paths, grad check."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flash_rl.agents.flashSAC.ag_ldc import (  # noqa: E402
    build_ag_ldc_modules,
    compute_actor_aux_loss,
    dynamics_consistency_weights,
    encode_pair,
    frozen_predict,
    residual_energy,
    update_predictor_with_calib,
)
from flash_rl.agents.flashSAC.agent import FlashSACConfig  # noqa: E402
from flash_rl.agents.flashSAC.latent_constraint import isolated_torch_rng  # noqa: E402
from flash_rl.agents.flashSAC.network import (  # noqa: E402
    FlashSACActor,
    FlashSACDoubleCritic,
    FlashSACTemperature,
)


def _minimal_cfg(**over) -> FlashSACConfig:
    base = dict(
        seed=0,
        normalize_reward=True,
        normalized_G_max=5.0,
        asymmetric_observation=False,
        device_type="cpu",
        buffer_max_length=1000,
        buffer_min_length=10,
        buffer_device_type="cpu",
        sample_batch_size=32,
        learning_rate_init=3e-4,
        learning_rate_peak=3e-4,
        learning_rate_end=1.5e-4,
        learning_rate_warmup_rate=0.0,
        learning_rate_warmup_step=0,
        learning_rate_decay_rate=1.0,
        learning_rate_decay_step=1,
        actor_num_blocks=2,
        actor_hidden_dim=32,
        actor_bc_alpha=0.0,
        actor_noise_zeta_mu=2.0,
        actor_noise_zeta_max=16,
        actor_update_period=2,
        critic_num_blocks=2,
        critic_hidden_dim=32,
        critic_num_bins=21,
        critic_min_v=-5.0,
        critic_max_v=5.0,
        critic_target_update_tau=0.01,
        temp_initial_value=0.01,
        temp_target_sigma=0.15,
        temp_target_entropy=-1.0,
        gamma=0.99,
        n_step=1,
        use_compile=False,
        compile_mode="default",
        use_amp=False,
        load_optimizer=True,
        load_reward_normalizer=True,
        enable_ag_ldc_large=True,
        enable_ag_ldc_small=True,
        enable_ag_ldc_support=True,
        ag_ldc_warmup_env_steps=0,
    )
    base.update(over)
    return FlashSACConfig(**base)  # type: ignore[arg-type]


def main() -> None:
    group = ROOT / "runs" / "sched_ag_ldc_1m"
    for exp in ["ag_ldc_large_only_seed0", "ag_ldc_small_only_seed0", "ag_ldc_combined_seed0"]:
        p = group / exp
        if p.exists():
            meta = p / "_launch_meta" / "run_meta.txt"
            if meta.exists() and "exit_code=0" in meta.read_text():
                raise SystemExit(f"Completed run exists, refuse overwrite: {p}")
    print("[ok] output paths clear or incomplete-only")

    # YAML keys present
    yaml_text = (ROOT / "configs" / "agent" / "flashSAC.yaml").read_text()
    for key in ["enable_ag_ldc_large", "enable_ag_ldc_small", "enable_ag_ldc_support"]:
        assert key in yaml_text
    assert "enable_fresh_stale_mixing: true" in yaml_text
    assert "age_decay_beta: 0.2" in yaml_text
    print("[ok] config keys + A+C defaults intact")

    cfg = _minimal_cfg()
    obs_dim, act_dim = 17, 6
    device = torch.device("cpu")
    actor = FlashSACActor(2, obs_dim, 32, act_dim).to(device)
    critic = FlashSACDoubleCritic(2, obs_dim + act_dim, 32, 21, -5.0, 5.0).to(device)
    temp = FlashSACTemperature(0.01).to(device)

    with isolated_torch_rng(0):
        mods = build_ag_ldc_modules(
            actor,
            num_blocks=2,
            input_dim=obs_dim,
            z_dim=32,
            action_dim=act_dim,
            pred_hidden=32,
            pred_lr=3e-4,
            device=device,
            quantile_q=0.9,
            r_ema=0.01,
        )

    B = 32
    obs = torch.randn(B, obs_dim)
    next_obs = torch.randn(B, obs_dim)
    act = torch.randn(B, act_dim)
    stats = update_predictor_with_calib(actor, mods, obs, act, next_obs, ema_tau=0.01)
    assert "ag_ldc/pred_loss" in stats
    print("[ok] predictor init + calib update")

    z, zt = encode_pair(actor, mods.target_trunk, obs, next_obs)
    zh = frozen_predict(mods.predictor, z, act)
    d = residual_energy(zh, zt)
    w, winfo = dynamics_consistency_weights(d, mods.r_res.value, gamma=0.5, kappa=10.0, w_min=0.2, w_max=1.5)
    assert abs(float(w.mean()) - 1.0) < 1e-5
    print("[ok] reweight path", {k: round(v, 4) for k, v in winfo.items() if k.endswith(("ESS_frac", "w_mean"))})

    act_pi = act.clone().requires_grad_(True)
    mods.pred_optimizer.zero_grad(set_to_none=True)
    for p in mods.predictor.parameters():
        assert p.grad is None
    # Make actor params require grad via a dummy path: use act_pi only
    loss, info = compute_actor_aux_loss(
        actor_network=actor,
        critic_network=critic,
        temperature_net=temp,
        predictor=mods.predictor,
        target_trunk=mods.target_trunk,
        obs=obs,
        next_obs=next_obs,
        actions_buf=act.detach(),
        actions_pi=act_pi,
        enable_small=True,
        enable_support=True,
        lambda_a=0.1,
        lambda_s=0.1,
        beta=0.5,
        knn_k=8,
        v_samples=2,
        adv_tau=1.0,
        action_sigma=1.0,
        r_supp=mods.r_supp.value,
        r_supp_floor=1e-6,
    )
    loss.backward()
    assert act_pi.grad is not None and float(act_pi.grad.abs().sum()) > 0
    for p in mods.predictor.parameters():
        assert p.grad is None
    print("[ok] aux loss grads -> a_pi, not phi", {k: info[k] for k in info if k.startswith("ag_ldc/L")})

    # Checkpoint dir writability
    ckpt = group / "_preflight_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save({"ok": True}, ckpt / "probe.pt")
    (ckpt / "probe.pt").unlink()
    print("[ok] checkpoint path writable", ckpt)

    # Scripts exist
    for s in ["scripts/run_ag_ldc_1m.sh", "scripts/run_ag_ldc_1m_chain.sh", "scripts/summarize_ag_ldc.py"]:
        assert (ROOT / s).exists()
    print("[ok] launch scripts present")
    print("PREFLIGHT_OK")


if __name__ == "__main__":
    main()

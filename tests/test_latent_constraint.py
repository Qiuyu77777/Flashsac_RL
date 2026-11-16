"""Unit tests for JEPA-inspired latent constraint MVP."""

from __future__ import annotations

import math

import torch

from flash_rl.agents.flashSAC.latent_constraint import (
    FlashSACActorTrunk,
    LatentDynamicsPredictor,
    backtrack_actor_params,
    copy_actor_trunk_to_target,
    ema_update_actor_trunk,
    isolated_torch_rng,
    param_delta_l2,
    param_l2_from_snap,
    prediction_error,
    representation_variance,
    snapshot_actor_params,
    update_latent_predictor,
)
from flash_rl.agents.flashSAC.network import FlashSACActor


def _make_actor(obs_dim: int = 4, act_dim: int = 2, hidden: int = 16, blocks: int = 1):
    return FlashSACActor(
        num_blocks=blocks,
        input_dim=obs_dim,
        hidden_dim=hidden,
        action_dim=act_dim,
    )


def test_encode_matches_trunk_after_copy():
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    obs = torch.randn(8, 4)
    z_a = actor.encode(obs, training=False)
    z_t = trunk.encode(obs, training=False)
    assert torch.allclose(z_a, z_t, atol=1e-5)


def test_prediction_error_shape_and_finite():
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    obs = torch.randn(8, 4)
    act = torch.randn(8, 2)
    nxt = torch.randn(8, 4)
    e = prediction_error(actor, trunk, pred, obs, act, nxt)
    assert e.ndim == 0
    assert torch.isfinite(e)


def test_predictor_train_reduces_loss():
    torch.manual_seed(0)
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=32)
    opt = torch.optim.Adam(pred.parameters(), lr=1e-2)
    obs = torch.randn(32, 4)
    act = torch.randn(32, 2)
    nxt = torch.randn(32, 4)
    e0 = prediction_error(actor, trunk, pred, obs, act, nxt).item()
    for _ in range(40):
        update_latent_predictor(actor, trunk, pred, opt, obs, act, nxt)
    e1 = prediction_error(actor, trunk, pred, obs, act, nxt).item()
    assert e1 < e0


def test_backtrack_accepts_when_delta_e_small():
    torch.manual_seed(1)
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    # Warm predictor so e is meaningful but small updates don't explode
    opt = torch.optim.Adam(pred.parameters(), lr=1e-2)
    obs = torch.randn(16, 4)
    act = torch.randn(16, 2)
    nxt = torch.randn(16, 4)
    for _ in range(20):
        update_latent_predictor(actor, trunk, pred, opt, obs, act, nxt)

    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    # Tiny param nudge
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(1e-6)
    info = backtrack_actor_params(
        actor, old, trunk, pred, obs, act, nxt, e_old, rho_out=1.0, alphas=(0.5, 0.25, 0.0)
    )
    assert info["latent/constraint_triggered"] == 0.0
    assert info["latent/alpha"] == 1.0


def test_backtrack_shrinks_or_skips_on_large_delta_e():
    torch.manual_seed(2)
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    opt = torch.optim.Adam(pred.parameters(), lr=1e-2)
    obs = torch.randn(16, 4)
    act = torch.randn(16, 2)
    nxt = torch.randn(16, 4)
    for _ in range(30):
        update_latent_predictor(actor, trunk, pred, opt, obs, act, nxt)

    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    # Large destructive update to trunk (increases prediction error vs EMA target)
    with torch.no_grad():
        for p in actor.embedder.parameters():
            p.add_(torch.randn_like(p) * 2.0)

    info = backtrack_actor_params(
        actor,
        old,
        trunk,
        pred,
        obs,
        act,
        nxt,
        e_old,
        rho_out=1e-6,
        alphas=(0.5, 0.25, 0.125, 0.0),
    )
    assert info["latent/constraint_triggered"] == 1.0
    assert info["latent/alpha"] < 1.0
    # Final Δe must satisfy constraint (α=0 ⇒ Δe≈0)
    assert info["latent/delta_e"] <= 1e-5 + 1e-6


def test_ema_moves_toward_online():
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    with torch.no_grad():
        for p in actor.embedder.parameters():
            p.add_(1.0)
    before = [p.clone() for p in trunk.parameters()]
    ema_update_actor_trunk(actor, trunk, tau=0.5)
    moved = any(not torch.allclose(b, a) for b, a in zip(before, trunk.parameters()))
    assert moved


def test_representation_variance_positive():
    actor = _make_actor()
    obs = torch.randn(32, 4)
    v = representation_variance(actor, obs)
    assert float(v.item()) >= 0.0


def test_alpha_writeback_sets_midpoint_and_logs_norm():
    """α=0.5 must write ψ_old + 0.5 Δψ into the module parameters."""
    torch.manual_seed(3)
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    opt = torch.optim.Adam(pred.parameters(), lr=1e-2)
    obs = torch.randn(16, 4)
    act = torch.randn(16, 2)
    nxt = torch.randn(16, 4)
    for _ in range(20):
        update_latent_predictor(actor, trunk, pred, opt, obs, act, nxt)

    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    with torch.no_grad():
        for p in actor.embedder.parameters():
            p.add_(torch.randn_like(p) * 3.0)
    new = snapshot_actor_params(actor)
    delta = [n - o for n, o in zip(new, old)]
    full_norm = param_delta_l2(delta)

    info = backtrack_actor_params(
        actor,
        old,
        trunk,
        pred,
        obs,
        act,
        nxt,
        e_old,
        rho_out=1e-12,
        alphas=(0.5, 0.0),
        apply=True,
    )
    assert info["latent/constraint_triggered"] == 1.0
    assert info["latent/alpha"] in (0.5, 0.0)
    mid = [o + 0.5 * d for o, d in zip(old, delta)]
    if info["latent/alpha"] == 0.5:
        for p, m in zip(actor.parameters(), mid):
            assert torch.allclose(p, m, atol=1e-6)
        assert abs(info["latent/param_delta_norm"] - full_norm) < 1e-5
        assert abs(info["latent/param_delta_norm_applied"] - 0.5 * full_norm) < 1e-5
    else:
        for p, o in zip(actor.parameters(), old):
            assert torch.allclose(p, o, atol=1e-6)


def test_apply_false_never_rewrites_params():
    torch.manual_seed(4)
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    obs = torch.randn(8, 4)
    act = torch.randn(8, 2)
    nxt = torch.randn(8, 4)
    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.1)
    after_step = snapshot_actor_params(actor)
    info = backtrack_actor_params(
        actor,
        old,
        trunk,
        pred,
        obs,
        act,
        nxt,
        e_old,
        rho_out=1e-20,
        alphas=(0.5, 0.0),
        apply=False,
    )
    assert info["latent/constraint_apply"] == 0.0
    assert info["latent/constraint_triggered"] == 0.0
    assert info["latent/alpha"] == 1.0
    for p, a in zip(actor.parameters(), after_step):
        assert torch.allclose(p, a)


def test_isolated_torch_rng_does_not_advance_global_stream():
    torch.manual_seed(0)
    probe_a = torch.randn(4).clone()
    torch.manual_seed(0)
    with isolated_torch_rng(12345):
        _ = FlashSACActorTrunk(1, 4, 16)
        _ = LatentDynamicsPredictor(16, 2, 16)
    probe_b = torch.randn(4).clone()
    assert torch.allclose(probe_a, probe_b)


def test_typical_actor_nudge_delta_e_far_below_old_rho():
    """Sanity: a tiny Adam-like nudge yields |Δe| ≪ 0.01 (explains silent 100k runs)."""
    torch.manual_seed(5)
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    opt = torch.optim.Adam(pred.parameters(), lr=1e-2)
    obs = torch.randn(32, 4)
    act = torch.randn(32, 2)
    nxt = torch.randn(32, 4)
    for _ in range(30):
        update_latent_predictor(actor, trunk, pred, opt, obs, act, nxt)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(1e-4 * torch.randn_like(p))
    e_new = prediction_error(actor, trunk, pred, obs, act, nxt)
    delta_e = float((e_new - e_old).item())
    assert abs(delta_e) < 0.01
    assert abs(delta_e) < 0.05
    assert abs(delta_e) < 0.2


def test_predictor_optimizer_excludes_actor_params():
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    opt = torch.optim.Adam(pred.parameters(), lr=1e-3)
    actor_ids = {id(p) for p in actor.parameters()}
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert opt_ids.isdisjoint(actor_ids)
    assert opt_ids == {id(p) for p in pred.parameters()}


def test_prediction_error_does_not_create_actor_grads():
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    obs = torch.randn(8, 4)
    act = torch.randn(8, 2)
    nxt = torch.randn(8, 4)
    actor.zero_grad(set_to_none=True)
    pred.zero_grad(set_to_none=True)
    e = prediction_error(actor, trunk, pred, obs, act, nxt)
    # even if caller tries to backward, e has no grad_fn under @torch.no_grad
    assert e.grad_fn is None
    assert all(p.grad is None for p in actor.parameters())


def _warm_latent(seed: int, warm_steps: int = 20):
    torch.manual_seed(seed)
    actor = _make_actor()
    trunk = FlashSACActorTrunk(num_blocks=1, input_dim=4, hidden_dim=16)
    copy_actor_trunk_to_target(actor, trunk)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=16)
    opt = torch.optim.Adam(pred.parameters(), lr=1e-2)
    obs = torch.randn(16, 4)
    act = torch.randn(16, 2)
    nxt = torch.randn(16, 4)
    for _ in range(warm_steps):
        update_latent_predictor(actor, trunk, pred, opt, obs, act, nxt)
    return actor, trunk, pred, obs, act, nxt


def test_param_constraint_alone_shrinks_large_update():
    """With loose ρ_out, tight ρ_param must still shrink α; final rel ≤ ρ_param."""
    actor, trunk, pred, obs, act, nxt = _warm_latent(20)
    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    new = snapshot_actor_params(actor)
    delta = [n - o for n, o in zip(new, old)]
    delta_norm = param_delta_l2(delta)
    psi_norm = param_l2_from_snap(old)
    rel_full = delta_norm / (psi_norm + 1e-12)
    assert rel_full > 0.0001
    rho_param = 0.4 * rel_full
    info = backtrack_actor_params(
        actor,
        old,
        trunk,
        pred,
        obs,
        act,
        nxt,
        e_old,
        rho_out=1_000_000.0,
        alphas=(0.5, 0.25, 0.125, 0.0),
        apply=True,
        enable_param_constraint=True,
        rho_param=rho_param,
    )
    assert info["latent/param_constraint_triggered"] == 1.0
    assert info["latent/e_constraint_triggered"] == 0.0
    assert info["latent/alpha"] <= 0.5
    assert info["latent/param_rel_norm_applied"] <= rho_param + 1e-9
    # No residual full-step params when α<1
    for p, o, d in zip(actor.parameters(), old, delta):
        assert torch.allclose(p, o + info["latent/alpha"] * d, atol=1e-6)


def test_error_constraint_alone_unaffected_by_disabled_param_ball():
    actor, trunk, pred, obs, act, nxt = _warm_latent(21)
    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    with torch.no_grad():
        for p in actor.embedder.parameters():
            p.add_(torch.randn_like(p) * 2.0)
    info = backtrack_actor_params(
        actor,
        old,
        trunk,
        pred,
        obs,
        act,
        nxt,
        e_old,
        rho_out=1e-6,
        alphas=(0.5, 0.25, 0.125, 0.0),
        apply=True,
        enable_param_constraint=False,
        rho_param=1e-20,
    )
    assert info["latent/param_constraint_enable"] == 0.0
    assert info["latent/param_constraint_triggered"] == 0.0
    assert info["latent/e_constraint_triggered"] == 1.0
    assert info["latent/alpha"] < 1.0
    assert info["latent/delta_e"] <= 1e-5 + 1e-6


def test_combined_alpha_satisfies_both_constraints():
    actor, trunk, pred, obs, act, nxt = _warm_latent(22)
    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    with torch.no_grad():
        for p in actor.embedder.parameters():
            p.add_(torch.randn_like(p) * 2.0)
    new = snapshot_actor_params(actor)
    delta = [n - o for n, o in zip(new, old)]
    rel_full = param_delta_l2(delta) / (param_l2_from_snap(old) + 1e-12)
    rho_param = 0.3 * rel_full
    info = backtrack_actor_params(
        actor,
        old,
        trunk,
        pred,
        obs,
        act,
        nxt,
        e_old,
        rho_out=1e-6,
        alphas=(0.5, 0.25, 0.125, 0.0),
        apply=True,
        enable_param_constraint=True,
        rho_param=rho_param,
    )
    assert info["latent/constraint_triggered"] == 1.0
    assert 0.0 <= info["latent/alpha"] <= 1.0
    assert info["latent/param_rel_norm_applied"] <= rho_param + 1e-9
    assert info["latent/delta_e"] <= 1e-6 + 1e-9
    for p, o, d in zip(actor.parameters(), old, delta):
        assert torch.allclose(p, o + info["latent/alpha"] * d, atol=1e-6)


def test_no_spurious_shrink_when_both_constraints_satisfied():
    actor, trunk, pred, obs, act, nxt = _warm_latent(23)
    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(1e-8)
    info = backtrack_actor_params(
        actor,
        old,
        trunk,
        pred,
        obs,
        act,
        nxt,
        e_old,
        rho_out=1.0,
        alphas=(0.5, 0.25, 0.0),
        apply=True,
        enable_param_constraint=True,
        rho_param=1.0,
    )
    assert info["latent/constraint_triggered"] == 0.0
    assert info["latent/alpha"] == 1.0
    assert info["latent/e_constraint_triggered"] == 0.0
    assert info["latent/param_constraint_triggered"] == 0.0


def test_combined_finite_and_alpha_in_unit_interval():
    actor, trunk, pred, obs, act, nxt = _warm_latent(24)
    old = snapshot_actor_params(actor)
    e_old = prediction_error(actor, trunk, pred, obs, act, nxt)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    info = backtrack_actor_params(
        actor,
        old,
        trunk,
        pred,
        obs,
        act,
        nxt,
        e_old,
        rho_out=1e-5,
        alphas=(0.5, 0.25, 0.125, 0.0),
        apply=True,
        enable_param_constraint=True,
        rho_param=5e-4,
    )
    assert 0.0 <= info["latent/alpha"] <= 1.0
    for _k, v in info.items():
        assert math.isfinite(v)

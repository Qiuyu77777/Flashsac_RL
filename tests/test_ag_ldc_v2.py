"""Non-training unit/grad checks for AG-LDC v2. No env interaction, no optimizer steps on SAC."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from flash_rl.agents.flashSAC.ag_ldc import QuantileEMA, residual_energy
from flash_rl.agents.flashSAC.ag_ldc_v2 import (
    AGLDCv2State,
    MedianEMA,
    RobustScaleEMA,
    actor_grad_diagnostics,
    actor_log_prob_of_action,
    ag_ldc_v2_enabled,
    ag_ldc_v2_needs_predictor,
    awr_weights,
    calibrate_support_threshold_v2,
    compute_actor_aux_loss_v2,
    confidence_gate,
    estimate_v_soft,
    local_neighbor_latents,
    soft_advantage_v2,
    support_distances,
)
from flash_rl.agents.flashSAC.latent_constraint import LatentDynamicsPredictor
from flash_rl.agents.flashSAC.layer import NormalTanhPolicy, UnitBatchNorm
from flash_rl.agents.flashSAC.network import FlashSACActor, FlashSACDoubleCritic, FlashSACTemperature


def _snapshot_actor_bn(actor: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, mod in actor.named_modules():
        if isinstance(mod, UnitBatchNorm):
            out[name] = (mod.running_mean.detach().clone(), mod.running_var.detach().clone())
    return out


def _bn_unchanged(
    before: dict[str, tuple[torch.Tensor, torch.Tensor]],
    after: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> bool:
    if before.keys() != after.keys():
        return False
    for k in before:
        m0, v0 = before[k]
        m1, v1 = after[k]
        if not torch.equal(m0, m1) or not torch.equal(v0, v1):
            return False
    return True


class _DummyCfg:
    enable_ag_ldc_v2_small = False
    enable_ag_ldc_v2_large_l1 = False
    enable_ag_ldc_v2_combined = False
    enable_ag_ldc_v2_latent_ablation = False


def _make_state() -> AGLDCv2State:
    return AGLDCv2State(
        adv_scale=RobustScaleEMA(decay=0.5, init=1.0, floor=1e-4),
        q_dis_scale=MedianEMA(decay=0.5, init=1.0, floor=1e-6),
        r_supp=QuantileEMA(q=0.6, ema=0.5, init=1e-3),
    )


def test_config_flags_default_off():
    cfg = _DummyCfg()
    assert ag_ldc_v2_enabled(cfg) is False
    assert ag_ldc_v2_needs_predictor(cfg) is False
    cfg.enable_ag_ldc_v2_small = True
    assert ag_ldc_v2_enabled(cfg) is True
    assert ag_ldc_v2_needs_predictor(cfg) is False
    cfg.enable_ag_ldc_v2_large_l1 = True
    assert ag_ldc_v2_needs_predictor(cfg) is True


def test_soft_advantage_definition():
    q = torch.tensor([2.0, 0.0, -1.0])
    v = torch.tensor([1.0, 1.0, 1.0])
    a, d_q, info = soft_advantage_v2(q, v, qs_pair=(q + 0.1, q - 0.1))
    assert torch.allclose(a, torch.tensor([1.0, -1.0, -2.0]))
    assert abs(info["ag_ldc_v2/A_pos_frac"] - 1.0 / 3.0) < 1e-5
    assert float(d_q.mean()) > 0


def test_awr_weights_stability_and_clip():
    A = torch.tensor([0.0, 1.0, 100.0, -5.0])
    c = torch.tensor([0.0, 1.0, 1.0, 1.0])
    w, info = awr_weights(
        A,
        c,
        eta=1.0,
        awr_temperature=1.0,
        awr_weight_clip=3.0,
        awr_min_weight=0.0,
        awr_max_weight=20.0,
        awr_normalize_weights=False,
    )
    assert float(w[0]) == 0.0  # gated off (c=0)
    # negative A → max(A,0)=0 → exp(0)=1, still confident
    assert float(w[3]) == 1.0
    # A=100 clipped to 3 → exp(3)≈20.08 then clamped to 20
    assert float(w[2]) <= 20.0 + 1e-5
    assert math.isfinite(info["ag_ldc_v2/awr_ESS"])


def test_confidence_gate_closes_on_weak_adv():
    state = _make_state()
    # Seed EMA with moderate scale
    for _ in range(5):
        state.adv_scale.update(torch.randn(32))
        state.q_dis_scale.update(torch.ones(32) * 0.5)
    A = torch.zeros(16)  # all weak
    dQ = torch.ones(16) * 0.1
    c, ok, info = confidence_gate(
        A,
        dQ,
        state,
        adv_confidence_threshold=1.0,
        q_disagreement_threshold=2.0,
        min_valid_fraction=0.05,
        confidence_gate_enabled=True,
        update_ema=False,
    )
    assert float(c.sum()) == 0.0
    assert ok is False
    assert info["ag_ldc_v2/gate_batch_ok"] == 0.0


def test_normal_tanh_log_prob_matches_jacobian():
    """Unsaturated u: forward log_prob must match log_prob_of_tanh_action(tanh(u))."""
    torch.manual_seed(0)
    pol = NormalTanhPolicy(hidden_dim=8, action_dim=2)
    x = torch.randn(8, 8)
    mean, std = pol.get_mean_and_std(x, training=True)
    # Moderate latent actions — avoid tanh saturation so atanh(tanh(u)) ≈ u
    u = mean + std * torch.randn_like(mean) * 0.3
    assert float(u.detach().abs().max()) < 2.5
    a = torch.tanh(u)
    dist = torch.distributions.Normal(mean, std)
    from flash_rl.agents.utils.distribution import safe_tanh_log_det_jacobian

    lp_fwd = (dist.log_prob(u) - safe_tanh_log_det_jacobian(u)).sum(-1)
    lp_re = pol.log_prob_of_tanh_action(x, a, training=True)
    max_abs = float((lp_fwd - lp_re).abs().max().item())
    assert torch.allclose(lp_fwd, lp_re, rtol=1e-5, atol=1e-5), f"max_abs_err={max_abs}"
    # Also: rsample forward path vs re-eval on its tanh action (unsaturated draws)
    a2, info = pol(x, training=True)
    # Filter to unsaturated samples only for strict check
    raw_proxy = 0.5 * (torch.log1p(a2.clamp(-1 + 1e-6, 1 - 1e-6)) - torch.log1p(-a2.clamp(-1 + 1e-6, 1 - 1e-6)))
    unsaturated = raw_proxy.abs().max(dim=-1).values < 2.0
    if unsaturated.any():
        lp2 = pol.log_prob_of_tanh_action(x, a2.detach(), training=True)
        err = (info["log_prob"] - lp2).abs()[unsaturated]
        max_abs_rs = float(err.max().item())
        assert torch.allclose(
            info["log_prob"][unsaturated], lp2[unsaturated], rtol=1e-4, atol=1e-4
        ), f"rsample max_abs_err={max_abs_rs}"


def test_log_prob_near_boundary_clamp_error_is_documented():
    """Near ±1 actions: clamp makes atanh path diverge from huge |u|; not a strict match."""
    torch.manual_seed(1)
    pol = NormalTanhPolicy(hidden_dim=8, action_dim=2)
    x = torch.zeros(4, 8)
    mean, std = pol.get_mean_and_std(x, training=True)
    # Large raw actions → tanh saturates
    u = torch.full_like(mean, 8.0)
    a = torch.tanh(u)
    from flash_rl.agents.utils.distribution import safe_tanh_log_det_jacobian

    dist = torch.distributions.Normal(mean, std)
    lp_true_u = (dist.log_prob(u) - safe_tanh_log_det_jacobian(u)).sum(-1)
    lp_re = pol.log_prob_of_tanh_action(x, a, training=True)
    max_abs = float((lp_true_u - lp_re).abs().max().item())
    # Expect material discrepancy due to clamp/atanh recovery of saturated tanh
    assert max_abs > 1e-2, f"expected clamp-induced gap, got max_abs={max_abs}"
    assert torch.isfinite(lp_re).all()


def test_actor_log_prob_unsaturated_allclose():
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    obs = torch.randn(8, 4)
    mean, std = actor.get_mean_and_std(obs, training=False)
    u = mean + std * torch.randn_like(mean) * 0.25
    a = torch.tanh(u)
    from flash_rl.agents.utils.distribution import safe_tanh_log_det_jacobian
    import torch.distributions as D

    dist = D.Normal(mean, std)
    lp_ref = (dist.log_prob(u) - safe_tanh_log_det_jacobian(u)).sum(-1)
    lp_act = actor.log_prob_of_tanh_action(obs, a, training=False)
    max_abs = float((lp_ref - lp_act).abs().max().item())
    assert torch.allclose(lp_ref, lp_act, rtol=1e-5, atol=1e-5), f"max_abs_err={max_abs}"


def test_actor_log_prob_grad_flows_to_actor_not_action_target():
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    obs = torch.randn(8, 4)
    a_leaf = torch.tanh(torch.randn(8, 2)).requires_grad_(True)
    # Production AWR detaches buffer actions before log-prob (targets are constants)
    lp = actor_log_prob_of_action(actor, obs, a_leaf.detach(), training=False)
    loss = -lp.mean()
    loss.backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert float(sum(g.detach().abs().sum().item() for g in grads)) > 0.0
    assert a_leaf.grad is None


def test_gate_off_small_loss_zero_and_no_grad():
    torch.manual_seed(1)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    critic = FlashSACDoubleCritic(
        num_blocks=1, input_dim=4 + 2, hidden_dim=16, num_bins=8, min_v=-10, max_v=10
    )
    temp = FlashSACTemperature(initial_value=0.1)
    state = _make_state()
    # Force EMA so gate never opens on zeros
    state.adv_scale.value = 10.0
    state.adv_scale.n_updates = 10
    state.q_dis_scale.value = 0.01
    state.q_dis_scale.n_updates = 10

    obs = torch.randn(16, 4)
    next_obs = torch.randn(16, 4)
    a_buf = torch.tanh(torch.randn(16, 2))
    a_pi = torch.tanh(torch.randn(16, 2, requires_grad=True))

    with torch.no_grad():
        actor(obs, training=True)
    bn_before = _snapshot_actor_bn(actor)

    loss, info, comps = compute_actor_aux_loss_v2(
        actor_network=actor,
        critic_network=critic,
        temperature_net=temp,
        obs=obs,
        next_obs=next_obs,
        actions_buf=a_buf,
        actions_pi=a_pi,
        state=state,
        enable_small=True,
        enable_support=False,
        enable_latent_ablation=False,
        gate_support_with_small=False,
        lambda_a=1.0,
        v_samples=2,
        confidence_gate_enabled=True,
        adv_confidence_threshold=1.0,
        q_disagreement_threshold=2.0,
        min_valid_fraction=0.05,
        awr_temperature=1.0,
        awr_weight_clip=3.0,
        awr_min_weight=0.0,
        awr_max_weight=20.0,
        awr_normalize_weights=True,
        lambda_s=0.1,
        knn_k=4,
        support_distance_mode="mean",
        r_supp_floor=1e-6,
        lambda_lat=0.1,
        beta_max=0.5,
        update_emas=False,
    )
    assert info["ag_ldc_v2/gate_batch_ok"] == 0.0
    assert float(loss.detach()) == 0.0
    assert info.get("ag_ldc_v2/small_active", 1.0) == 0.0
    # Zero aux must not attach a graph (no spurious Actor grads)
    assert loss.grad_fn is None
    assert comps["small"].grad_fn is None
    # Gate closed: AWR log-prob path not entered; Advantage uses training=False — BN unchanged
    assert _bn_unchanged(bn_before, _snapshot_actor_bn(actor))


def test_support_distances_mean_vs_min():
    torch.manual_seed(0)
    b, k, d = 8, 3, 4
    z_hat = torch.randn(b, d)
    mu = torch.randn(b, d)
    z_n = torch.randn(b, k, d)
    d_mean, d_min, d_all = support_distances(z_hat, mu, z_n)
    assert d_mean.shape == (b,)
    assert d_min.shape == (b,)
    assert torch.allclose(d_min, d_all.min(dim=1).values)
    # D_mean equals residual to mu
    assert torch.allclose(d_mean, residual_energy(z_hat, mu))
    # Min is not the same as mean in general
    assert not torch.allclose(d_mean, d_min)


def test_reference_latent_detach_no_grad_into_neighbors():
    torch.manual_seed(0)
    pred = LatentDynamicsPredictor(z_dim=4, action_dim=2, hidden_dim=8)
    z = torch.randn(8, 4, requires_grad=True)
    z_tgt = torch.randn(8, 4, requires_grad=True)
    a_pi = torch.randn(8, 2, requires_grad=True)
    mu, z_n, _ = local_neighbor_latents(z.detach(), z_tgt.detach(), k=3)
    from flash_rl.agents.flashSAC.ag_ldc import frozen_predict

    z_hat = frozen_predict(pred, z.detach(), a_pi)
    d_mean, _, _ = support_distances(z_hat, mu.detach(), z_n.detach())
    loss = d_mean.mean()
    loss.backward()
    assert z.grad is None
    assert z_tgt.grad is None
    assert a_pi.grad is not None
    # Predictor params must not get grads (frozen functional_call)
    assert all(p.grad is None for p in pred.parameters())


def test_combined_gate_zeros_both_when_closed():
    torch.manual_seed(2)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    critic = FlashSACDoubleCritic(
        num_blocks=1, input_dim=4 + 2, hidden_dim=16, num_bins=8, min_v=-10, max_v=10
    )
    temp = FlashSACTemperature(initial_value=0.1)
    pred = LatentDynamicsPredictor(z_dim=16, action_dim=2, hidden_dim=32)
    # Use actor encode as fake trunk
    trunk = actor
    state = _make_state()
    state.adv_scale.value = 50.0
    state.adv_scale.n_updates = 5
    state.r_supp.value = 0.01

    obs = torch.randn(16, 4)
    next_obs = torch.randn(16, 4)
    a_buf = torch.tanh(torch.randn(16, 2))
    a_pi = torch.tanh(torch.randn(16, 2, requires_grad=True))

    loss, info, comps = compute_actor_aux_loss_v2(
        actor_network=actor,
        critic_network=critic,
        temperature_net=temp,
        obs=obs,
        next_obs=next_obs,
        actions_buf=a_buf,
        actions_pi=a_pi,
        state=state,
        predictor=pred,
        target_trunk=trunk,
        enable_small=True,
        enable_support=True,
        enable_latent_ablation=False,
        gate_support_with_small=True,
        lambda_a=1.0,
        v_samples=2,
        confidence_gate_enabled=True,
        adv_confidence_threshold=1.0,
        q_disagreement_threshold=2.0,
        min_valid_fraction=0.05,
        awr_temperature=1.0,
        awr_weight_clip=3.0,
        awr_min_weight=0.0,
        awr_max_weight=20.0,
        awr_normalize_weights=True,
        lambda_s=1.0,
        knn_k=4,
        support_distance_mode="mean",
        r_supp_floor=1e-6,
        lambda_lat=0.1,
        beta_max=0.5,
        update_emas=False,
    )
    assert info.get("ag_ldc_v2/gate_batch_ok", 1.0) == 0.0
    assert float(loss.detach()) == 0.0
    assert info.get("ag_ldc_v2/small_active", 1.0) == 0.0
    assert info.get("ag_ldc_v2/support_active", 1.0) == 0.0


def test_support_calib_clamps_radius():
    state = _make_state()
    z = torch.randn(32, 4)
    z_tgt = z + 0.01 * torch.randn(32, 4)
    info = calibrate_support_threshold_v2(
        state, z, z_tgt, k=5, support_radius_min=1e-4, support_radius_max=0.5
    )
    assert 1e-4 - 1e-9 <= info["ag_ldc_v2/R_supp"] <= 0.5 + 1e-9


def test_nan_inf_guard_in_advantage():
    q = torch.tensor([1.0, float("nan"), float("inf")])
    v = torch.zeros(3)
    a, _, _ = soft_advantage_v2(q, v)
    assert torch.isfinite(a).all()


def test_grad_diagnostics_runs():
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=8, action_dim=2)
    obs = torch.randn(4, 4)
    actions, info = actor(obs, training=True)
    sac = (-info["log_prob"].mean())  # dummy
    small = (actions**2).mean()
    comps = {"small": small, "support": torch.zeros((), requires_grad=True), "latent": torch.zeros(())}
    # zeros without grad_fn — diagnostics should handle
    comps["support"] = torch.zeros(())
    diag = actor_grad_diagnostics(actor, sac, comps)
    assert "ag_ldc_v2/grad_norm_sac" in diag
    assert math.isfinite(diag["ag_ldc_v2/grad_norm_sac"])


def test_flashsac_config_v2_defaults_off():
    from flash_rl.agents.flashSAC.agent import FlashSACConfig
    import dataclasses

    fields = {f.name: f for f in dataclasses.fields(FlashSACConfig)}
    assert fields["enable_ag_ldc_v2_small"].default is False
    assert fields["enable_ag_ldc_v2_large_l1"].default is False
    assert fields["enable_ag_ldc_v2_combined"].default is False
    assert fields["enable_ag_ldc_v2_latent_ablation"].default is False


def test_estimate_v_soft_does_not_update_actor_bn_running_stats():
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    critic = FlashSACDoubleCritic(
        num_blocks=1, input_dim=4 + 2, hidden_dim=16, num_bins=8, min_v=-10, max_v=10
    )
    temp = FlashSACTemperature(initial_value=0.1)
    obs = torch.randn(16, 4)
    # Prime BN with a train-mode forward so buffers are non-trivial / ready to move
    with torch.no_grad():
        actor(obs, training=True)
    before = _snapshot_actor_bn(actor)
    assert len(before) > 0
    _ = estimate_v_soft(actor, critic, temp, obs, v_samples=4)
    after = _snapshot_actor_bn(actor)
    assert _bn_unchanged(before, after), "estimate_v_soft must not mutate Actor UnitBatchNorm buffers"


def test_sac_train_forward_still_updates_bn():
    """Control: SAC-style training=True Actor forward must still update BN running stats."""
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    obs = torch.randn(16, 4)
    before = _snapshot_actor_bn(actor)
    with torch.no_grad():
        actor(obs, training=True)
    after = _snapshot_actor_bn(actor)
    assert not _bn_unchanged(before, after), "SAC train forward should update BN running stats"


def test_v2_disabled_flags_and_arms_off_aux_zero():
    """v2 fully off / arms off: no aux contribution (A+C path unchanged at loss level)."""
    cfg = _DummyCfg()
    assert ag_ldc_v2_enabled(cfg) is False
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    critic = FlashSACDoubleCritic(
        num_blocks=1, input_dim=4 + 2, hidden_dim=16, num_bins=8, min_v=-10, max_v=10
    )
    temp = FlashSACTemperature(initial_value=0.1)
    state = _make_state()
    obs = torch.randn(8, 4)
    loss, _, _ = compute_actor_aux_loss_v2(
        actor_network=actor,
        critic_network=critic,
        temperature_net=temp,
        obs=obs,
        next_obs=torch.randn(8, 4),
        actions_buf=torch.tanh(torch.randn(8, 2)),
        actions_pi=torch.tanh(torch.randn(8, 2, requires_grad=True)),
        state=state,
        enable_small=False,
        enable_support=False,
        enable_latent_ablation=False,
        gate_support_with_small=False,
        lambda_a=0.1,
        v_samples=2,
        confidence_gate_enabled=True,
        adv_confidence_threshold=1.0,
        q_disagreement_threshold=2.0,
        min_valid_fraction=0.05,
        awr_temperature=1.0,
        awr_weight_clip=3.0,
        awr_min_weight=0.0,
        awr_max_weight=20.0,
        awr_normalize_weights=True,
        lambda_s=0.1,
        knn_k=4,
        support_distance_mode="mean",
        r_supp_floor=1e-6,
        lambda_lat=0.1,
        beta_max=0.5,
        update_emas=False,
    )
    assert float(loss.detach()) == 0.0
    assert loss.grad_fn is None


def test_awr_log_prob_path_does_not_update_bn():
    """Test A: Small AWR log-prob forward must not mutate Actor BN running stats."""
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    obs = torch.randn(16, 4)
    a_buf = torch.tanh(torch.randn(16, 2))
    with torch.no_grad():
        actor(obs, training=True)
    before = _snapshot_actor_bn(actor)
    assert len(before) > 0
    _ = actor_log_prob_of_action(actor, obs, a_buf, training=False)
    assert _bn_unchanged(before, _snapshot_actor_bn(actor))


def test_awr_log_prob_path_grads_to_actor_not_buffer_action():
    """Test B: AWR log-prob backward yields finite nonzero Actor grads; no target-action grads."""
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    critic = FlashSACDoubleCritic(
        num_blocks=1, input_dim=4 + 2, hidden_dim=16, num_bins=8, min_v=-10, max_v=10
    )
    temp = FlashSACTemperature(initial_value=0.1)
    state = _make_state()
    # Open batch gate: positive-A only filter, no MAD threshold; accept empty-pos as ok floor 0
    obs = torch.randn(32, 4)
    next_obs = torch.randn(32, 4)
    a_buf = torch.tanh(torch.randn(32, 2))
    a_buf_leaf = a_buf.detach().clone().requires_grad_(True)
    a_pi = torch.tanh(torch.randn(32, 2, requires_grad=True))

    loss, info, comps = compute_actor_aux_loss_v2(
        actor_network=actor,
        critic_network=critic,
        temperature_net=temp,
        obs=obs,
        next_obs=next_obs,
        actions_buf=a_buf_leaf,
        actions_pi=a_pi,
        state=state,
        enable_small=True,
        enable_support=False,
        enable_latent_ablation=False,
        gate_support_with_small=False,
        lambda_a=1.0,
        v_samples=2,
        confidence_gate_enabled=False,
        adv_confidence_threshold=1.0,
        q_disagreement_threshold=2.0,
        min_valid_fraction=0.0,
        awr_temperature=1.0,
        awr_weight_clip=3.0,
        awr_min_weight=0.0,
        awr_max_weight=20.0,
        awr_normalize_weights=True,
        lambda_s=0.1,
        knn_k=4,
        support_distance_mode="mean",
        r_supp_floor=1e-6,
        lambda_lat=0.1,
        beta_max=0.5,
        update_emas=False,
    )
    assert info.get("ag_ldc_v2/small_active", 0.0) == 1.0
    assert comps["small"].grad_fn is not None
    actor.zero_grad(set_to_none=True)
    comps["small"].backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert float(sum(float(g.detach().abs().sum()) for g in grads)) > 0.0
    assert a_buf_leaf.grad is None or float(a_buf_leaf.grad.abs().sum()) == 0.0


def test_awr_active_aux_does_not_update_bn():
    """Test A (full aux): active Small AWR through compute_actor_aux_loss_v2 leaves BN unchanged."""
    torch.manual_seed(0)
    actor = FlashSACActor(num_blocks=1, input_dim=4, hidden_dim=16, action_dim=2)
    critic = FlashSACDoubleCritic(
        num_blocks=1, input_dim=4 + 2, hidden_dim=16, num_bins=8, min_v=-10, max_v=10
    )
    temp = FlashSACTemperature(initial_value=0.1)
    state = _make_state()
    obs = torch.randn(32, 4)
    with torch.no_grad():
        actor(obs, training=True)
    before = _snapshot_actor_bn(actor)
    _, info, _ = compute_actor_aux_loss_v2(
        actor_network=actor,
        critic_network=critic,
        temperature_net=temp,
        obs=obs,
        next_obs=torch.randn(32, 4),
        actions_buf=torch.tanh(torch.randn(32, 2)),
        actions_pi=torch.tanh(torch.randn(32, 2)),
        state=state,
        enable_small=True,
        enable_support=False,
        enable_latent_ablation=False,
        gate_support_with_small=False,
        lambda_a=1.0,
        v_samples=2,
        confidence_gate_enabled=False,
        adv_confidence_threshold=1.0,
        q_disagreement_threshold=2.0,
        min_valid_fraction=0.0,
        awr_temperature=1.0,
        awr_weight_clip=3.0,
        awr_min_weight=0.0,
        awr_max_weight=20.0,
        awr_normalize_weights=True,
        lambda_s=0.1,
        knn_k=4,
        support_distance_mode="mean",
        r_supp_floor=1e-6,
        lambda_lat=0.1,
        beta_max=0.5,
        update_emas=False,
    )
    assert info.get("ag_ldc_v2/small_active", 0.0) == 1.0
    assert _bn_unchanged(before, _snapshot_actor_bn(actor))

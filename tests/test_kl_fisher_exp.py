"""Ablation rules for the three Fisher experiments. Schemes A/B/C stay unchanged."""

import math

import torch

from flash_rl.agents.flashSAC.actor_opt.base import build_actor_opt_controller
from flash_rl.agents.flashSAC.actor_opt.kl_abc import per_state_fisher
from flash_rl.agents.flashSAC.actor_opt.kl_fisher_exp import (
    KLFisherAnneal,
    cosine_delta,
    needs_one_halving,
    propose_alpha,
    weighted_fisher,
)
from flash_rl.agents.flashSAC.network import FlashSACActor
from flash_rl.agents.utils.network import Network


def test_cosine_radius_runs_from_012_to_002():
    assert abs(cosine_delta(0.0) - 0.12) < 1e-12
    assert abs(cosine_delta(1.0) - 0.02) < 1e-12
    corridor = KLFisherAnneal(use_jacobian=False, use_corridor=True)
    corridor.set_progress(0)
    assert abs(corridor._delta() - 0.12) < 1e-12
    corridor.set_progress(1_000_000)
    corridor.k_hat = 0.01
    assert abs(corridor._delta() - math.sqrt(0.02 * 2.5 * 0.01)) < 1e-12


def test_one_halving_then_keep():
    assert abs(propose_alpha(8.0, 0.04, 0.05, 1e-8) - math.sqrt(2 * 0.04 / (8.0 + 1e-8))) < 1e-12
    alpha = propose_alpha(2.0, 0.05, 0.05, 1e-8)
    assert abs(alpha - math.sqrt((2.0 * 0.05) / (2.0 + 1e-8))) < 1e-12
    assert needs_one_halving(1.0, 0.05, alpha, 0.05)
    assert not needs_one_halving(1.0, 0.05, 0.05, 0.05)
    assert max(0.5 * alpha, 0.05) > 0.0


def test_jacobian_weight_scales_fisher():
    mean = torch.zeros(2, 3)
    std = torch.ones(2, 3)
    full = mean + 0.2
    raw = per_state_fisher(mean, std, full, std)
    weighted = weighted_fisher(mean, std, full, std, eta=0.05)
    assert torch.allclose(weighted, raw * 1.05)


def test_experiment_step_never_drops_the_update():
    torch.manual_seed(0)
    net = FlashSACActor(1, 4, 16, 2)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    actor = Network(net, optimizer=opt, use_weight_normalization=True)
    obs = torch.randn(16, 4)
    loss = net(obs, training=True)[0].pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    ctrl = KLFisherAnneal(use_jacobian=False, use_corridor=False)
    ctrl.horizon = 100
    ctrl.set_progress(100)
    ctrl.set_context(batch={"actor_observation": obs}, device=obs.device)
    ctrl.after_backward(actor)
    info = ctrl.run_optimizer_step(actor)
    assert info["actor_opt/alpha_step"] > 0.0
    assert info["actor_opt/kl_skipped"] == 0.0
    assert info["actor_opt/kl_halves"] <= 1.0
    assert "actor_opt/kl_eff_before" in info
    assert "actor_opt/kl_delta" in info
    assert build_actor_opt_controller(type("C", (), {"actor_opt_method": "kl_fisher_anneal"})()).method_name == "kl_fisher_anneal"
    assert build_actor_opt_controller(type("C", (), {"actor_opt_method": "kl_fisher_anneal_jac"})()).method_name == "kl_fisher_anneal_jac"
    assert build_actor_opt_controller(type("C", (), {"actor_opt_method": "kl_fisher_corridor"})()).method_name == "kl_fisher_corridor"

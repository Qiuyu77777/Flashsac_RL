"""Formulas for the three written KL schemes."""

import math

import torch

from flash_rl.agents.flashSAC.actor_opt.base import build_actor_opt_controller
from flash_rl.agents.flashSAC.actor_opt.kl_abc import (
    KLSchemeA,
    bottom_fraction_mean,
    corridor_delta,
    delta_base,
    fisher_quadratic,
    jacobian_weighted_kl_vector,
    per_state_fisher,
)
from flash_rl.agents.flashSAC.actor_opt.kl_calibrated import interpolated_kl
from flash_rl.agents.flashSAC.actor_opt.kl_core import pre_tanh_gaussian_kl_vector
from flash_rl.agents.flashSAC.network import FlashSACActor
from flash_rl.agents.utils.network import Network


def test_bottom_90_drops_the_largest_tenth():
    v = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1000.0])
    # 10 samples, keep 9. The 1000 is dropped. Mean of 1..9 is 5.
    assert abs(bottom_fraction_mean(v, 0.90) - 5.0) < 1e-6


def test_fisher_step_matches_the_quadratic():
    mean = torch.zeros(4, 3)
    std = torch.ones(4, 3)
    dmu = torch.tensor([0.4, -0.2, 0.1])
    mean_full = mean + dmu
    g = per_state_fisher(mean, std, mean_full, std)
    g_f = bottom_fraction_mean(g, 0.90)
    delta = 0.05
    alpha = fisher_quadratic(g_f, delta, 1e-12)
    # Pure mean shift, small α: path KL equals (1/2) α² g_F.
    k = float(interpolated_kl(mean, std, mean_full, std, alpha))
    assert abs(k - delta) < 1e-4
    assert 0.0 < alpha < 1.0


def test_scheme_b_corridor_endpoints():
    assert abs(delta_base(0.0, 0.12, 0.02) - 0.12) < 1e-12
    assert abs(delta_base(1.0, 0.12, 0.02) - 0.02) < 1e-12
    # K̂ init makes the start radius equal δ_start.
    d0 = corridor_delta(0.0, 0.12 / 2.5)
    assert abs(d0 - 0.12) < 1e-12
    # Late K̂≈0.01 tightens to about 0.022, inside [0.01, 0.04].
    d1 = corridor_delta(1.0, 0.01)
    assert abs(d1 - math.sqrt(0.02 * 2.5 * 0.01)) < 1e-12
    assert abs(d1 - 0.02236) < 1e-4
    # A huge accepted KL cannot leave the corridor, and cannot reach 0.005.
    huge = corridor_delta(0.0, 1e6)
    assert abs(huge - 0.24) < 1e-12
    assert huge > 0.005


def test_jacobian_weight_shrinks_saturated_moves():
    std = torch.tensor([[0.05]])
    quiet = torch.zeros(1, 1)
    loud = torch.tensor([[3.0]])
    moved = torch.tensor([[4.0]])
    raw = pre_tanh_gaussian_kl_vector(moved, std, loud, std)
    weighted = jacobian_weighted_kl_vector(moved, std, loud, std, eta=0.05)
    assert float(weighted) < 0.1 * float(raw)
    # At μ=0 the weight is 1+η, so the KL is 1.05 times the unweighted KL.
    shift = torch.tensor([[0.2]])
    raw0 = pre_tanh_gaussian_kl_vector(shift, torch.ones(1, 1), quiet, torch.ones(1, 1))
    w0 = jacobian_weighted_kl_vector(shift, torch.ones(1, 1), quiet, torch.ones(1, 1), eta=0.05)
    assert abs(float(w0) - 1.05 * float(raw0)) < 1e-4


def test_scheme_a_keeps_a_step_and_uses_the_early_floor():
    torch.manual_seed(0)
    actor_net = FlashSACActor(1, 4, 16, 2)
    opt = torch.optim.Adam(actor_net.parameters(), lr=1e-2)
    actor = Network(actor_net, optimizer=opt, use_weight_normalization=True)
    obs = torch.randn(8, 4)
    loss = actor_net(obs, training=True)[0].pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    ctrl = KLSchemeA(delta=1e-6, alpha_min=0.05, alpha_min_early=0.1, early_fraction=0.05, horizon=100)
    ctrl.set_progress(0)
    ctrl.set_context(batch={"actor_observation": obs}, device=obs.device)
    ctrl.after_backward(actor)
    info = ctrl.run_optimizer_step(actor)
    assert info["actor_opt/alpha"] >= 0.1 - 1e-8
    assert info["actor_opt/kl_skipped"] == 0.0
    assert info["actor_opt/kl_halves"] <= 2.0
    built = build_actor_opt_controller(type("C", (), {"actor_opt_method": "kl_a"})())
    assert built.method_name == "kl_a"
    assert build_actor_opt_controller(type("C", (), {"actor_opt_method": "kl_b"})()).method_name == "kl_b"
    assert build_actor_opt_controller(type("C", (), {"actor_opt_method": "kl_c"})()).method_name == "kl_c"

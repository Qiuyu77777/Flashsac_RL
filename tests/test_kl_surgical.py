"""The three written surgical KL changes."""

import math

import torch

from flash_rl.agents.flashSAC.actor_opt.base import build_actor_opt_controller
from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion
from flash_rl.agents.flashSAC.actor_opt.kl_core import pre_tanh_gaussian_kl_vector
from flash_rl.agents.flashSAC.actor_opt.kl_surgical import (
    KLDelta08,
    KLReverse,
    KLSplit,
    reverse_kl_vector,
    split_batch_means,
)


def _cfg(method: str):
    return type("C", (), {"actor_opt_method": method})()


def test_split_sums_to_the_original_kl():
    mean_old = torch.tensor([[0.2, -0.4, 0.1]])
    std_old = torch.tensor([[0.8, 1.1, 0.5]])
    mean_new = torch.tensor([[0.5, -0.1, 0.0]])
    std_new = torch.tensor([[0.6, 1.4, 0.55]])
    d_mu, d_sigma = split_batch_means(mean_new, std_new, mean_old, std_old)
    original = float(pre_tanh_gaussian_kl_vector(mean_new, std_new, mean_old, std_old).mean())
    assert abs((d_mu + d_sigma) - original) < 1e-6


def test_split_budgets_match_the_written_numbers():
    ctrl = build_actor_opt_controller(_cfg("kl_split"))
    assert isinstance(ctrl, KLSplit)
    assert ctrl.delta_mu == 0.08
    assert ctrl.delta_sigma == 0.015
    assert ctrl.max_tries == 4
    assert ctrl.shrink == 0.5
    assert ctrl.alpha_min == 0.125


def test_mean_shift_can_pass_while_a_variance_jump_fails():
    # Pure mean shift: D_σ = 0, D_μ = 0.07, which is inside 0.08.
    dmu = math.sqrt(0.14)
    mean_old = torch.zeros(1, 1)
    std = torch.ones(1, 1)
    mean_new = torch.tensor([[dmu]])
    d_mu, d_sigma = split_batch_means(mean_new, std, mean_old, std)
    assert abs(d_mu - 0.07) < 1e-6
    assert abs(d_sigma) < 1e-6
    assert d_mu <= 0.08 and d_sigma <= 0.015

    # Variance ratio 0.85, no mean shift: D_μ = 0 and D_σ > 0.015.
    std_new = torch.full((1, 1), 0.85)
    d_mu, d_sigma = split_batch_means(mean_old, std_new, mean_old, std)
    assert abs(d_mu) < 1e-6
    assert d_sigma > 0.015


def test_delta08_is_the_original_search_with_a_wider_budget():
    ctrl = build_actor_opt_controller(_cfg("kl_delta08"))
    assert isinstance(ctrl, KLDelta08)
    assert isinstance(ctrl, KLTrustRegion)
    assert ctrl.kl_threshold == 0.08
    assert ctrl.max_tries == 4
    assert ctrl.shrink == 0.5
    assert ctrl.alpha_min == 0.125
    original = build_actor_opt_controller(_cfg("kl"))
    assert original.kl_threshold == 0.05


def test_reverse_kl_matches_the_written_formula():
    mean_old = torch.tensor([[0.3, -0.2]])
    std_old = torch.tensor([[0.7, 1.2]])
    mean_new = torch.tensor([[0.1, 0.4]])
    std_new = torch.tensor([[0.4, 1.5]])
    got = float(reverse_kl_vector(mean_new, std_new, mean_old, std_old))
    manual = 0.0
    for d in range(2):
        sig = float(std_old[0, d])
        sig_p = float(std_new[0, d])
        mu = float(mean_old[0, d])
        mu_p = float(mean_new[0, d])
        manual += 2.0 * math.log(sig_p / sig) + (sig**2 + (mu_p - mu) ** 2) / sig_p**2 - 1.0
    manual *= 0.5
    assert abs(got - manual) < 1e-6
    ctrl = build_actor_opt_controller(_cfg("kl_rev"))
    assert isinstance(ctrl, KLReverse)
    assert ctrl.kl_threshold == 0.05
    assert ctrl.max_tries == 4
    assert ctrl.shrink == 0.5
    assert ctrl.alpha_min == 0.125

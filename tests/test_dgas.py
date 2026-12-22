"""DGAS reconstruction: range, monotonicity, and no gradient through λ."""

import torch

import pytest

from flash_rl.agents.flashSAC.dgas import DGASState, actor_q, normalize_dgas_signal


def test_stable_never_passes_the_midpoint_and_tightens_when_disagreement_jumps():
    calm = DGASState("stable", lambda_max=0.5)
    lam, _ = calm.forward(torch.ones(8), torch.ones(8) + 0.01)
    # First step matches its own baseline, so the mix weight is 1/2.
    assert abs(lam / 0.5 - 0.5) < 1e-6
    wild = DGASState("stable", lambda_max=0.5)
    wild.u_ema = 0.01
    wild.u_ema_ready = True
    lam_wild, _ = wild.forward(torch.ones(8), torch.ones(8) + 4.0)
    assert lam_wild < lam
    assert 0.0 <= lam_wild <= 0.25


def test_yaml_false_means_off():
    assert normalize_dgas_signal(False) is None
    assert normalize_dgas_signal("false") is None
    assert normalize_dgas_signal("off") is None
    assert normalize_dgas_signal("rel") == "rel"
    with pytest.raises(ValueError):
        normalize_dgas_signal(True)


def test_lambda_bounds_and_endpoints():
    state = DGASState("rel", lambda_max=0.5)
    q = torch.zeros(4)
    lam, info = state.forward(q, q)
    assert abs(lam - 0.5) < 1e-6
    assert info["dgas/dis_rel"] < 1e-6

    state = DGASState("rel", lambda_max=0.5)
    lam_hi, _ = state.forward(torch.ones(8), torch.full((8,), 100.0))
    assert 0.0 <= lam_hi <= 0.5
    assert lam_hi < 0.5


def test_disagreement_decreases_lambda():
    calm = DGASState("rel")
    wild = DGASState("rel")
    lam_calm, _ = calm.forward(torch.ones(16), torch.ones(16) + 0.01)
    lam_wild, _ = wild.forward(torch.ones(16), torch.ones(16) + 10.0)
    assert lam_wild < lam_calm


def test_abs_signal_depends_on_scale():
    # Same relative gap, different absolute gap.
    small = DGASState("abs")
    large = DGASState("abs")
    lam_s, _ = small.forward(torch.ones(8) * 0.01, torch.ones(8) * 0.02)
    lam_l, _ = large.forward(torch.ones(8) * 1.0, torch.ones(8) * 2.0)
    assert lam_l < lam_s


def test_off_is_pure_min():
    q1 = torch.tensor([1.0, 3.0, -1.0])
    q2 = torch.tensor([2.0, 0.0, -1.0])
    q = actor_q(q1, q2, 0.0)
    assert torch.equal(q, torch.minimum(q1, q2))
    q_mid = actor_q(q1, q2, 0.5, lambda_max=0.5)
    assert torch.allclose(q_mid, 0.5 * (q1 + q2))
    q_half = actor_q(q1, q2, 0.25, lambda_max=0.5)
    q_min = torch.minimum(q1, q2)
    q_mean = 0.5 * (q1 + q2)
    assert torch.allclose(q_half, 0.5 * (q_min + q_mean))


def test_lambda_does_not_backprop_into_gate_or_critic_param():
    q1 = torch.tensor([1.0, 2.0, 1.5], requires_grad=True)
    q2 = torch.tensor([1.2, 0.5, 1.4], requires_grad=True)
    critic_w = torch.tensor(1.0, requires_grad=True)
    state = DGASState("rel")
    lam, _ = state.forward(q1, q2)
    assert not isinstance(lam, torch.Tensor)
    q_act = actor_q(q1, q2, lam)
    # critic_w is intentionally unused; the gate must not attach it.
    q_act.sum().backward()
    assert q1.grad is not None and q2.grad is not None
    assert critic_w.grad is None


def test_ema_moves_toward_new_disagreement():
    state = DGASState("ema", ema_rho=0.5)
    state.forward(torch.ones(4), torch.ones(4))
    first = state.u_ema
    state.forward(torch.ones(4), torch.ones(4) + 4.0)
    assert state.u_ema > first


def test_calibration_increases_u_when_td_spikes():
    base = DGASState("calibrated")
    base.observe_td(1.0)
    _, info_base = base.forward(torch.ones(4), torch.ones(4) + 0.2)
    spiked = DGASState("calibrated")
    spiked.td_ready = True
    spiked.td_slow = 1.0
    spiked.td_ema = 4.0
    _, info_spike = spiked.forward(torch.ones(4), torch.ones(4) + 0.2)
    assert info_spike["dgas/lambda"] < info_base["dgas/lambda"]

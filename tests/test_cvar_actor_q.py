"""Lower-tail CVaR weights for the actor Q. Does not touch critic CE."""

import torch

from flash_rl.agents.flashSAC.cvar_q import lower_tail_cvar, mix_actor_q


def test_fractional_last_atom():
    # F = [0.2, 0.5, 1.0], beta=0.4 → K=2 (1-based), residual 0.2.
    # w = [0.2/0.4, 0.2/0.4, 0] = [0.5, 0.5, 0], Q = 5.
    log_p = torch.tensor([0.2, 0.3, 0.5]).log()
    z = torch.tensor([0.0, 10.0, 100.0])
    q = lower_tail_cvar(log_p, z, beta=0.4)
    assert torch.allclose(q, torch.tensor(5.0))


def test_mass_inside_first_atom_is_that_atom():
    log_p = torch.tensor([0.8, 0.2]).log()
    z = torch.tensor([1.0, 10.0])
    q = lower_tail_cvar(log_p, z, beta=0.3)
    assert torch.allclose(q, torch.tensor(1.0))


def test_beta_one_matches_mean_and_lambda_zero_is_identity():
    log_p = torch.log_softmax(torch.tensor([[0.2, 1.5, -0.4], [0.0, 0.0, 2.0]]), dim=-1)
    z = torch.tensor([-5.0, 0.0, 5.0])
    mean = (log_p.exp() * z).sum(-1)
    assert torch.allclose(lower_tail_cvar(log_p, z, beta=1.0), mean)
    mixed, _ = mix_actor_q(mean, log_p, z, beta=0.7, lam=0.0)
    assert torch.allclose(mixed, mean)


def test_two_heads_min_uses_mixed_values():
    log_p = torch.tensor(
        [
            [0.5, 0.5, 0.0],
            [0.0, 0.2, 0.8],
        ]
    ).log().clamp_min(-50)
    # renormalize the exact zeros
    p = log_p.exp()
    p = p / p.sum(-1, keepdim=True)
    log_p = p.log()
    z = torch.tensor([0.0, 10.0, 20.0])
    mean = (p * z).sum(-1)
    mixed, cvar = mix_actor_q(mean, log_p, z, beta=0.5, lam=0.4)
    # head 0: F1=0.5, Q_cvar = z0 = 0, mean = 5, mix = 0.6*5 = 3
    # head 1: F=[0, 0.2, 1], K index 2, w = [0, 0.2/0.5, 0.3/0.5] = [0, 0.4, 0.6]
    # Q_cvar = 0.4*10 + 0.6*20 = 16, mean = 0.2*10+0.8*20 = 18, mix = 0.6*18+0.4*16 = 17.2
    assert torch.allclose(cvar, torch.tensor([0.0, 16.0]), atol=1e-5)
    assert torch.allclose(mixed, torch.tensor([3.0, 17.2]), atol=1e-5)
    assert torch.minimum(mixed[0], mixed[1]).item() == mixed[0].item()

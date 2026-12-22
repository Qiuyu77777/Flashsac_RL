"""Lower-tail CVaR of a categorical critic, used only as the actor's scalar Q.

The critic cross-entropy, support, target network, and temperature are untouched.
"""

from __future__ import annotations

import torch

from flash_rl.agents.utils.network import Network


def critic_bin_values(critic: Network) -> torch.Tensor:
    net = getattr(critic.network, "_orig_mod", critic.network)
    return net.predictor.bin_values


def lower_tail_cvar(
    log_prob: torch.Tensor,
    bin_values: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Discrete lower-tail CVaR. log_prob is (..., M), bin_values broadcasts over M."""
    beta_f = float(beta)
    if not 0.0 < beta_f <= 1.0:
        raise ValueError(f"cvar_beta must be in (0, 1], got {beta_f}")

    probs = log_prob.exp()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    cdf = torch.cumsum(probs, dim=-1)
    reached = cdf >= beta_f
    k = reached.to(dtype=torch.long).argmax(dim=-1)
    k = torch.where(reached.any(dim=-1), k, torch.full_like(k, probs.shape[-1] - 1))

    k_prev = (k - 1).clamp_min(0)
    f_prev = cdf.gather(-1, k_prev.unsqueeze(-1)).squeeze(-1)
    f_prev = torch.where(k == 0, torch.zeros_like(f_prev), f_prev)
    residual = (beta_f - f_prev).clamp_min(0.0)

    m_idx = torch.arange(probs.shape[-1], device=probs.device).view(*([1] * (probs.ndim - 1)), -1)
    k_exp = k.unsqueeze(-1)
    weights = torch.where(m_idx < k_exp, probs / beta_f, torch.zeros_like(probs))
    weights = torch.where(m_idx == k_exp, residual.unsqueeze(-1) / beta_f, weights)

    atoms = bin_values.reshape(-1).to(dtype=probs.dtype, device=probs.device)
    return (weights * atoms.view(*([1] * (probs.ndim - 1)), -1)).sum(dim=-1)


def mix_actor_q(
    q_mean: torch.Tensor,
    log_prob: torch.Tensor,
    bin_values: torch.Tensor,
    *,
    beta: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (per-head mixed Q, per-head CVaR). q_mean is the distributional expectation."""
    lam_f = float(lam)
    if not 0.0 <= lam_f <= 1.0:
        raise ValueError(f"cvar_lambda must be in [0, 1], got {lam_f}")
    q_cvar = lower_tail_cvar(log_prob, bin_values, beta)
    q_tilde = (1.0 - lam_f) * q_mean + lam_f * q_cvar
    return q_tilde, q_cvar

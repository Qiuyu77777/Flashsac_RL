"""Lightweight JEPA-inspired latent dynamics constraint (MVP).

Does not replace Actor/Critic losses. Adds:
  - z = Actor.encode(s)
  - hat_z = g_phi(z, a)
  - target z from EMA actor trunk
  - after a tentative actor Adam step, backtrack α along Δψ if Δe > ρ_out

Adam momentums are NOT rewound when α<1 (see docs/latent_constraint.md).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Sequence

import torch
import torch.nn as nn

from flash_rl.agents.flashSAC.layer import FlashSACBlock, FlashSACEmbedder, UnitRMSNorm


class FlashSACActorTrunk(nn.Module):
    """State encoder trunk matching FlashSACActor.encode (no policy head)."""

    def __init__(self, num_blocks: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedder = FlashSACEmbedder(input_dim=input_dim, hidden_dim=hidden_dim)
        self.encoder = nn.ModuleList([FlashSACBlock(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)

    def encode(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        x = self.embedder(observations, training)
        for block in self.encoder:
            x = block(x, training)
        return self.post_norm(x)

    def forward(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        return self.encode(observations, training)


class LatentDynamicsPredictor(nn.Module):
    """g_φ(z_t, a_t) → ẑ_{t+1}."""

    def __init__(self, z_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, z_dim),
        )

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, actions], dim=-1))


def _underlying_module(module: nn.Module) -> nn.Module:
    """Unwrap torch.compile OptimizedModule if present."""
    return getattr(module, "_orig_mod", module)


def actor_encode(actor_network: nn.Module, obs: torch.Tensor, training: bool) -> torch.Tensor:
    net = _underlying_module(actor_network)
    return net.encode(obs, training=training)


def _trunk_param_pairs(online_actor: nn.Module, target_trunk: nn.Module):
    src = _underlying_module(online_actor)
    tgt = _underlying_module(target_trunk)
    src_mods = (src.embedder, src.encoder, src.post_norm)
    tgt_mods = (tgt.embedder, tgt.encoder, tgt.post_norm)
    for s_m, t_m in zip(src_mods, tgt_mods):
        for p_s, p_t in zip(s_m.parameters(), t_m.parameters()):
            yield p_s, p_t


@torch.no_grad()
def copy_actor_trunk_to_target(online_actor: nn.Module, target_trunk: nn.Module) -> None:
    for p_s, p_t in _trunk_param_pairs(online_actor, target_trunk):
        p_t.copy_(p_s)


@torch.no_grad()
def ema_update_actor_trunk(online_actor: nn.Module, target_trunk: nn.Module, tau: float) -> None:
    for p_s, p_t in _trunk_param_pairs(online_actor, target_trunk):
        p_t.lerp_(p_s, tau)


@torch.no_grad()
def prediction_error(
    actor_network: nn.Module,
    target_trunk: nn.Module,
    predictor: nn.Module,
    obs: torch.Tensor,
    actions: torch.Tensor,
    next_obs: torch.Tensor,
) -> torch.Tensor:
    """Scalar mean over batch of (1/d)||ẑ_{t+1} - z_tgt||².

    Fully no-grad: never attaches to Actor/Critic graphs.
    """
    z = actor_encode(actor_network, obs, training=False)
    z_hat = predictor(z, actions)
    z_tgt = actor_encode(target_trunk, next_obs, training=False)
    # mean over feature dim == (1/d) * sum of squares
    return ((z_hat - z_tgt) ** 2).mean()


@torch.no_grad()
def representation_variance(actor_network: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    z = actor_encode(actor_network, obs, training=False)
    return z.var(dim=0, unbiased=False).mean()


def _snapshot_params(module: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _param_delta(new_snap: Sequence[torch.Tensor], old_snap: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return [n - o for n, o in zip(new_snap, old_snap)]


@torch.no_grad()
def _set_params_from_old_plus_scaled_delta(
    module: nn.Module,
    old_snap: Sequence[torch.Tensor],
    delta: Sequence[torch.Tensor],
    alpha: float,
) -> None:
    for p, o, d in zip(module.parameters(), old_snap, delta):
        p.copy_(o + alpha * d)


def param_delta_l2(delta: Sequence[torch.Tensor]) -> float:
    """Euclidean norm of a parameter-space delta (list of tensors)."""
    total = 0.0
    for d in delta:
        total += float(d.detach().float().pow(2).sum().item())
    return total**0.5


def param_l2_from_snap(snap: Sequence[torch.Tensor]) -> float:
    """Euclidean norm of a parameter snapshot (||ψ||_2)."""
    return param_delta_l2(snap)


def _param_rel_ok(alpha: float, rel_full: float, rho_param: float) -> bool:
    """α·||Δψ|| / (||ψ||+ε) ≤ ρ_param  (rel_full already includes /(||ψ||+ε))."""
    return float(alpha) * rel_full <= float(rho_param) + 1e-15


@torch.no_grad()
def backtrack_actor_params(
    actor_network: nn.Module,
    old_snap: Sequence[torch.Tensor],
    target_trunk: nn.Module,
    predictor: nn.Module,
    obs: torch.Tensor,
    actions: torch.Tensor,
    next_obs: torch.Tensor,
    e_old: torch.Tensor,
    rho_out: float,
    alphas: Sequence[float],
    apply: bool = True,
    enable_param_constraint: bool = False,
    rho_param: float = 0.001,
    param_eps: float = 1e-12,
) -> dict[str, float]:
    """After a full optimizer step, shrink Δψ along the same direction if constraints fail.

    Error-ball: Δe = e(ψ_old+αΔψ) - e(ψ_old) ≤ ρ_out.
    Optional param-ball (Combined): α·||Δψ||_2 / (||ψ_old||_2 + ε) ≤ ρ_param.

    When both are enabled, the largest α in `alphas` that satisfies *all* active
    constraints is chosen (α=1 is accepted when the full step already complies).

    `alphas` should be descending in (0, 1], optionally ending with 0.0.
    If `apply` is False, only measure Δe / norms; leave parameters at the full step
    (predictor-only / monitor mode).
    """
    new_snap = _snapshot_params(actor_network)
    delta = _param_delta(new_snap, old_snap)
    delta_norm = param_delta_l2(delta)
    psi_norm = param_l2_from_snap(old_snap)
    rel_full = delta_norm / (psi_norm + float(param_eps))
    e_full = prediction_error(actor_network, target_trunk, predictor, obs, actions, next_obs)
    delta_e_full = float((e_full - e_old).item())

    e_ok_full = delta_e_full <= float(rho_out)
    param_ok_full = (not enable_param_constraint) or _param_rel_ok(1.0, rel_full, float(rho_param))
    would_trigger_e = 0.0 if e_ok_full else 1.0
    would_trigger_param = 0.0 if param_ok_full else 1.0
    would_trigger = 1.0 if (would_trigger_e > 0.5 or would_trigger_param > 0.5) else 0.0

    triggered_e = 0.0
    triggered_param = 0.0
    triggered = 0.0
    both_triggered = 0.0
    chosen = 1.0
    if apply and would_trigger > 0.5:
        triggered_e = would_trigger_e
        triggered_param = would_trigger_param
        triggered = would_trigger
        both_triggered = (
            1.0 if (triggered_e > 0.5 and triggered_param > 0.5) else 0.0
        )
        chosen = 0.0
        accepted = False
        for alpha in alphas:
            a = float(alpha)
            if a >= 1.0 - 1e-12:
                continue
            if enable_param_constraint and not _param_rel_ok(a, rel_full, float(rho_param)):
                continue
            _set_params_from_old_plus_scaled_delta(actor_network, old_snap, delta, a)
            e_a = prediction_error(actor_network, target_trunk, predictor, obs, actions, next_obs)
            if float((e_a - e_old).item()) <= float(rho_out):
                chosen = a
                accepted = True
                break
        if not accepted:
            _set_params_from_old_plus_scaled_delta(actor_network, old_snap, delta, 0.0)
            chosen = 0.0

    e_final = prediction_error(actor_network, target_trunk, predictor, obs, actions, next_obs)
    return {
        "latent/e_old": float(e_old.item()),
        "latent/e_full": float(e_full.item()),
        "latent/e_new": float(e_final.item()),
        "latent/delta_e": float((e_final - e_old).item()),
        "latent/delta_e_full": delta_e_full,
        "latent/delta_e_full_pos": 1.0 if delta_e_full > 0.0 else 0.0,
        "latent/alpha": chosen,
        "latent/constraint_triggered": triggered,
        "latent/e_constraint_triggered": triggered_e,
        "latent/param_constraint_triggered": triggered_param,
        "latent/both_constraints_triggered": both_triggered,
        "latent/update_skipped": 1.0 if chosen <= 0.0 and triggered > 0.5 else 0.0,
        "latent/param_delta_norm": delta_norm,
        "latent/param_delta_norm_applied": delta_norm * chosen,
        "latent/param_psi_norm": psi_norm,
        "latent/param_rel_norm": rel_full,
        "latent/param_rel_norm_applied": rel_full * chosen,
        "latent/param_constraint_enable": 1.0 if enable_param_constraint else 0.0,
        "latent/constraint_apply": 1.0 if apply else 0.0,
    }


@contextmanager
def isolated_torch_rng(seed: int):
    """Run init under `seed`, then restore prior CPU/CUDA RNG states.

    Prevents latent-module weight init from advancing the global RNG stream used by
    exploration noise / actor sampling (a confirmed source of train-trajectory drift).
    """
    cpu_state = torch.get_rng_state()
    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = torch.cuda.get_rng_state_all()
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def update_latent_predictor(
    actor_network: nn.Module,
    target_trunk: nn.Module,
    predictor: nn.Module,
    optimizer: torch.optim.Optimizer,
    obs: torch.Tensor,
    actions: torch.Tensor,
    next_obs: torch.Tensor,
) -> dict[str, float]:
    """Train g_φ only; encoder/target are stop-grad for this loss."""
    with torch.no_grad():
        z = actor_encode(actor_network, obs, training=False)
        z_tgt = actor_encode(target_trunk, next_obs, training=False)
    z_hat = predictor(z, actions)
    loss = ((z_hat - z_tgt) ** 2).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return {"latent/pred_loss": float(loss.detach().item())}


def snapshot_actor_params(actor_network: nn.Module) -> list[torch.Tensor]:
    return _snapshot_params(actor_network)

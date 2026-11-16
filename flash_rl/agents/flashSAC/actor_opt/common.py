"""Shared helpers for Actor-opt controllers (no loss changes)."""

from __future__ import annotations

from typing import Iterable

import torch
from flash_rl.agents.utils.network import Network


def actor_trainable_params(actor: Network) -> list[torch.nn.Parameter]:
    net = getattr(actor.network, "_orig_mod", actor.network)
    return [p for p in net.parameters() if p.requires_grad]


def global_grad_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            return float("nan")
        total += float(g.pow(2).sum().item())
    return total ** 0.5


def grad_direction_sketch(
    parameters: Iterable[torch.nn.Parameter],
    *,
    max_elems: int = 4096,
) -> torch.Tensor | None:
    """Cheap flattened grad sketch for cosine tracking (detached, CPU-friendly)."""
    chunks: list[torch.Tensor] = []
    n = 0
    for p in parameters:
        if p.grad is None:
            continue
        flat = p.grad.detach().reshape(-1)
        if not torch.isfinite(flat).all():
            return None
        take = min(flat.numel(), max_elems - n)
        if take <= 0:
            break
        chunks.append(flat[:take].float().cpu())
        n += take
        if n >= max_elems:
            break
    if not chunks:
        return None
    v = torch.cat(chunks, dim=0)
    nrm = float(v.norm().item())
    if nrm < 1e-12:
        return None
    return v / nrm


def cosine_similarity(a: torch.Tensor | None, b: torch.Tensor | None) -> float:
    if a is None or b is None:
        return 1.0
    n = min(a.numel(), b.numel())
    if n == 0:
        return 1.0
    aa = a[:n]
    bb = b[:n]
    denom = float(aa.norm().item() * bb.norm().item())
    if denom < 1e-12:
        return 1.0
    return float(torch.dot(aa, bb).item() / denom)


def get_param_group_lrs(optimizer: torch.optim.Optimizer) -> list[float]:
    return [float(pg["lr"]) for pg in optimizer.param_groups]


def set_param_group_lrs(optimizer: torch.optim.Optimizer, lrs: list[float]) -> None:
    for pg, lr in zip(optimizer.param_groups, lrs):
        pg["lr"] = float(lr)


def scale_param_group_lrs(optimizer: torch.optim.Optimizer, alpha: float) -> list[float]:
    """Multiply each pg lr by alpha; return the pre-scale (nominal) lrs."""
    nominal = get_param_group_lrs(optimizer)
    set_param_group_lrs(optimizer, [lr * alpha for lr in nominal])
    return nominal


def pre_tanh_gaussian_kl(
    mean_new: torch.Tensor,
    std_new: torch.Tensor,
    mean_old: torch.Tensor,
    std_old: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> float:
    """Mean batch KL(π_new || π_old) for diagonal Gaussians (pre-tanh)."""
    var_new = std_new.pow(2)
    var_old = std_old.pow(2).clamp_min(eps)
    # 0.5 * sum_i [ 2 log(σ_old/σ_new) + (σ_new^2 + (μ_new-μ_old)^2)/σ_old^2 - 1 ]
    term = (
        2.0 * (torch.log(std_old.clamp_min(eps)) - torch.log(std_new.clamp_min(eps)))
        + (var_new + (mean_new - mean_old).pow(2)) / var_old
        - 1.0
    )
    # sum over action dims, mean over batch
    kl = 0.5 * term.sum(dim=-1).mean()
    return float(kl.item())


def snapshot_params(actor: Network) -> dict[str, torch.Tensor]:
    net = getattr(actor.network, "_orig_mod", actor.network)
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def restore_params(actor: Network, snap: dict[str, torch.Tensor]) -> None:
    net = getattr(actor.network, "_orig_mod", actor.network)
    net.load_state_dict(snap, strict=True)


def snapshot_optimizer(optimizer: torch.optim.Optimizer) -> dict:
    # state_dict already deep-copies tensor values
    return optimizer.state_dict()


def restore_optimizer(optimizer: torch.optim.Optimizer, snap: dict) -> None:
    optimizer.load_state_dict(snap)


def get_actor_mean_std(
    actor: Network,
    observations: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    net = getattr(actor.network, "_orig_mod", actor.network)
    with torch.no_grad():
        mean, std = net.get_mean_and_std(observations, training=False)
    return mean.detach(), std.detach()

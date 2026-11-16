"""Advantage-Guided Latent Dynamics Constraint (AG-LDC) v1.2.

Independent of old LC Actor backtrack / rho_out / rho_param.

Arms:
  - Large-only: Dynamics-Consistency Reweighting on real transitions.
  - Small-only: Local Advantage Guidance on z_hat_pi = g(z, a_pi).
  - Combined: Guidance + Empirical Support Constraint on z_hat_pi.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn

from flash_rl.agents.flashSAC.latent_constraint import (
    FlashSACActorTrunk,
    LatentDynamicsPredictor,
    actor_encode,
    copy_actor_trunk_to_target,
    ema_update_actor_trunk,
)


def residual_energy(z_hat: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
    """Per-sample D = ||z_hat - z_tgt||^2 / d  (mean over feature dim)."""
    d = z_hat.shape[-1]
    return ((z_hat - z_tgt) ** 2).sum(dim=-1) / float(d)


class QuantileEMA:
    """Slow EMA of a streaming quantile estimate from calib residuals."""

    def __init__(self, q: float = 0.9, ema: float = 0.01, init: float = 1e-3):
        self.q = float(q)
        self.ema = float(ema)
        self.value = float(init)
        self.n_updates = 0

    def update(self, samples: torch.Tensor) -> float:
        if samples.numel() == 0:
            return self.value
        qv = float(torch.quantile(samples.detach().float().flatten(), self.q).item())
        if self.n_updates == 0:
            self.value = qv
        else:
            self.value = (1.0 - self.ema) * self.value + self.ema * qv
        self.n_updates += 1
        return self.value


@dataclass
class AGLDCModules:
    target_trunk: FlashSACActorTrunk
    predictor: LatentDynamicsPredictor
    pred_optimizer: torch.optim.Optimizer
    r_res: QuantileEMA
    r_supp: QuantileEMA


def build_ag_ldc_modules(
    actor_network: nn.Module,
    *,
    num_blocks: int,
    input_dim: int,
    z_dim: int,
    action_dim: int,
    pred_hidden: int,
    pred_lr: float,
    device: torch.device,
    quantile_q: float,
    r_ema: float,
) -> AGLDCModules:
    trunk = FlashSACActorTrunk(num_blocks=num_blocks, input_dim=input_dim, hidden_dim=z_dim).to(device)
    predictor = LatentDynamicsPredictor(z_dim=z_dim, action_dim=action_dim, hidden_dim=pred_hidden).to(device)
    copy_actor_trunk_to_target(actor_network, trunk)
    trunk.eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    use_fused = device.type == "cuda" and torch.cuda.is_available()
    opt = torch.optim.Adam(predictor.parameters(), lr=pred_lr, fused=use_fused)
    return AGLDCModules(
        target_trunk=trunk,
        predictor=predictor,
        pred_optimizer=opt,
        r_res=QuantileEMA(q=quantile_q, ema=r_ema),
        r_supp=QuantileEMA(q=quantile_q, ema=r_ema),
    )


@torch.no_grad()
def encode_pair(
    actor_network: nn.Module,
    target_trunk: nn.Module,
    obs: torch.Tensor,
    next_obs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    z = actor_encode(actor_network, obs, training=False)
    z_tgt = actor_encode(target_trunk, next_obs, training=False)
    return z, z_tgt


def update_predictor_with_calib(
    actor_network: nn.Module,
    mods: AGLDCModules,
    obs: torch.Tensor,
    actions: torch.Tensor,
    next_obs: torch.Tensor,
    ema_tau: float,
) -> dict[str, float]:
    """Train g on first half; calibrate residual quantile on second half (pre-step scores)."""
    n = int(obs.shape[0])
    n_train = max(1, n // 2)
    train_sl = slice(0, n_train)
    calib_sl = slice(n_train, n) if n_train < n else slice(0, n)

    with torch.no_grad():
        z_all, z_tgt_all = encode_pair(actor_network, mods.target_trunk, obs, next_obs)
        z_hat_pre = mods.predictor(z_all, actions)
        d_pre = residual_energy(z_hat_pre, z_tgt_all)
        mods.r_res.update(d_pre[calib_sl])

    z = z_all[train_sl].detach()
    z_tgt = z_tgt_all[train_sl].detach()
    a = actions[train_sl]
    z_hat = mods.predictor(z, a)
    loss = ((z_hat - z_tgt) ** 2).mean()
    mods.pred_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    mods.pred_optimizer.step()
    ema_update_actor_trunk(actor_network, mods.target_trunk, ema_tau)

    return {
        "ag_ldc/pred_loss": float(loss.detach().item()),
        "ag_ldc/R_res": float(mods.r_res.value),
        "ag_ldc/D_calib_mean": float(d_pre[calib_sl].mean().item()),
        "ag_ldc/D_calib_p90": float(torch.quantile(d_pre[calib_sl].float(), 0.9).item()),
    }


@torch.no_grad()
def dynamics_consistency_weights(
    d_res: torch.Tensor,
    r_res: float,
    *,
    gamma: float,
    kappa: float,
    w_min: float,
    w_max: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Soft dynamics-consistency reweighting; mean-normalized, floored, clamped."""
    w_raw = torch.sigmoid(kappa * (float(r_res) - d_res))
    w = (1.0 - float(gamma)) + float(gamma) * w_raw
    w = w.clamp(min=float(w_min), max=float(w_max))
    w = w / (w.mean().clamp_min(1e-8))
    ess = float((w.sum() ** 2 / (w.pow(2).sum().clamp_min(1e-12))).item())
    info = {
        "ag_ldc/w_mean": float(w.mean().item()),
        "ag_ldc/w_std": float(w.std(unbiased=False).item()),
        "ag_ldc/w_min": float(w.min().item()),
        "ag_ldc/w_max": float(w.max().item()),
        "ag_ldc/ESS": ess,
        "ag_ldc/ESS_frac": ess / max(float(w.numel()), 1.0),
        "ag_ldc/violation_rate_res": float((d_res > float(r_res)).float().mean().item()),
        "ag_ldc/D_res_mean": float(d_res.mean().item()),
    }
    return w, info


@torch.no_grad()
def soft_advantage(
    q_buf: torch.Tensor,
    v_soft: torch.Tensor,
    *,
    tau_a: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    a = q_buf - v_soft
    pos = a > 0
    w = torch.nn.functional.softplus(a / float(tau_a)) * pos.float()
    if float(w.sum().item()) <= 0.0:
        w = torch.zeros_like(w)
    else:
        w = w / w.mean().clamp_min(1e-8)
    info = {
        "ag_ldc/A_mean": float(a.mean().item()),
        "ag_ldc/A_std": float(a.std(unbiased=False).item()),
        "ag_ldc/A_pos_frac": float(pos.float().mean().item()),
    }
    return a, w, info


@torch.no_grad()
def local_advantage_direction(
    z: torch.Tensor,
    z_tgt: torch.Tensor,
    actions_buf: torch.Tensor,
    adv_w: torch.Tensor,
    *,
    k: int,
    action_sigma: float,
) -> torch.Tensor:
    """State-local kNN + buffer-action kernel; no global positive-A mean."""
    b, d = z.shape
    k = min(max(int(k), 1), max(b - 1, 1))
    # pairwise distances
    dist = torch.cdist(z, z)  # [B,B]
    dist.fill_diagonal_(float("inf"))
    knn_idx = dist.topk(k, largest=False).indices  # [B,k]

    # gather neighbors
    z_n = z[knn_idx]  # [B,k,d]
    zt_n = z_tgt[knn_idx]
    a_n = actions_buf[knn_idx]
    w_n = adv_w[knn_idx]  # [B,k]

    a_c = actions_buf.unsqueeze(1)
    act_ker = torch.exp(-((a_n - a_c) ** 2).sum(dim=-1) / (float(action_sigma) ** 2 + 1e-8))
    u = w_n * act_ker  # [B,k]
    u_sum = u.sum(dim=1, keepdim=True).clamp_min(1e-8)  # [B,1]
    delta = zt_n - z_n
    d_a = (u.unsqueeze(-1) * delta).sum(dim=1) / u_sum  # [B,d]
    # if all weights zero, direction = 0
    zero_rows = (u.sum(dim=1) <= 0).unsqueeze(-1)
    d_a = torch.where(zero_rows, torch.zeros_like(d_a), d_a)
    norms = d_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return d_a / norms

@torch.no_grad()
def local_next_mean(z: torch.Tensor, z_tgt: torch.Tensor, k: int) -> torch.Tensor:
    b = z.shape[0]
    k = min(max(int(k), 1), max(b - 1, 1))
    dist = torch.cdist(z, z)
    dist.fill_diagonal_(float("inf"))
    knn_idx = dist.topk(k, largest=False).indices
    return z_tgt[knn_idx].mean(dim=1)


def frozen_predict(predictor: nn.Module, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Forward g with no grad into phi (weights treated as constants).

    Detach parameters via functional_call so restoring requires_grad before
    backward cannot accidentally train phi.
    """
    params = {n: p.detach() for n, p in predictor.named_parameters()}
    buffers = {n: b for n, b in predictor.named_buffers()}
    return torch.func.functional_call(predictor, {**params, **buffers}, (z, actions))


def compute_actor_aux_loss(
    *,
    actor_network: nn.Module,
    critic_network: nn.Module,
    temperature_net: nn.Module,
    predictor: nn.Module,
    target_trunk: nn.Module,
    obs: torch.Tensor,
    next_obs: torch.Tensor,
    actions_buf: torch.Tensor,
    actions_pi: torch.Tensor,
    enable_small: bool,
    enable_support: bool,
    lambda_a: float,
    lambda_s: float,
    beta: float,
    knn_k: int,
    v_samples: int,
    adv_tau: float,
    action_sigma: float,
    r_supp: float,
    r_supp_floor: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Advantage guidance and/or empirical support constraint on z_hat_pi.

    Gradients flow only through actions_pi (and thus the actor). Predictor phi frozen.
    """
    info: dict[str, float] = {}
    device = actions_pi.device
    aux = torch.zeros((), device=device)

    with torch.no_grad():
        z, z_tgt = encode_pair(actor_network, target_trunk, obs, next_obs)

    if enable_small or enable_support:
        # Soft Advantage (for small / logging)
        with torch.no_grad():
            qs_buf, _ = critic_network(observations=obs, actions=actions_buf, training=False)
            q_buf = torch.minimum(qs_buf[0], qs_buf[1])
            temp = temperature_net().detach()
            # MC V_soft
            vs = []
            for _ in range(max(int(v_samples), 1)):
                # sample from actor policy head without building actor graph for V
                a_s, ainfo = _sample_actions_no_grad(actor_network, obs)
                qs_s, _ = critic_network(observations=obs, actions=a_s, training=False)
                q_s = torch.minimum(qs_s[0], qs_s[1])
                vs.append(q_s - temp * ainfo["log_prob"])
            v_soft = torch.stack(vs, dim=0).mean(dim=0)
            _a, adv_w, ainfo = soft_advantage(q_buf, v_soft, tau_a=adv_tau)
            info.update(ainfo)
            d_a = local_advantage_direction(
                z, z_tgt, actions_buf, adv_w, k=knn_k, action_sigma=action_sigma
            )
            z_star = z + float(beta) * d_a

        z_hat_pi = frozen_predict(predictor, z.detach(), actions_pi)

        if enable_small:
            l_adv = residual_energy(z_hat_pi, z_star.detach()).mean()
            aux = aux + float(lambda_a) * l_adv
            info["ag_ldc/L_adv"] = float(l_adv.detach().item())
            info["ag_ldc/guidance_mag"] = float((z_star - z).norm(dim=-1).mean().item())

        if enable_support:
            with torch.no_grad():
                mu = local_next_mean(z, z_tgt, knn_k)
                # calib support distances of real next states for R update happens outside;
                # here use provided r_supp
            d_supp = residual_energy(z_hat_pi, mu.detach())
            thr = max(float(r_supp), float(r_supp_floor))
            l_supp = torch.relu(d_supp - thr).pow(2).mean()
            aux = aux + float(lambda_s) * l_supp
            info["ag_ldc/L_supp"] = float(l_supp.detach().item())
            info["ag_ldc/D_supp_mean"] = float(d_supp.detach().mean().item())
            info["ag_ldc/support_violation_rate"] = float((d_supp.detach() > thr).float().mean().item())
            info["ag_ldc/R_supp"] = thr

    return aux, info


def _sample_actions_no_grad(actor_network: nn.Module, obs: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    net = getattr(actor_network, "_orig_mod", actor_network)
    with torch.no_grad():
        actions, info = net(obs, training=True)
    return actions, info


@torch.no_grad()
def calibrate_support_threshold(
    mods: AGLDCModules,
    z: torch.Tensor,
    z_tgt: torch.Tensor,
    k: int,
) -> dict[str, float]:
    mu = local_next_mean(z, z_tgt, k)
    d_real = residual_energy(z_tgt, mu)
    mods.r_supp.update(d_real)
    return {
        "ag_ldc/R_supp": float(mods.r_supp.value),
        "ag_ldc/D_supp_real_mean": float(d_real.mean().item()),
    }


def ag_ldc_enabled(cfg: Any) -> bool:
    return bool(
        getattr(cfg, "enable_ag_ldc_large", False)
        or getattr(cfg, "enable_ag_ldc_small", False)
        or getattr(cfg, "enable_ag_ldc_support", False)
        or getattr(cfg, "enable_ag_ldc_predictor", False)
    )

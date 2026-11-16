"""Advantage-Guided Latent Dynamics Constraint (AG-LDC) v2.

Small v2: confidence-gated Advantage-weighted policy regression (AWR / log-π).
Large L1: tighter empirical latent support on z_hat_pi = g(z, a_pi).
Combined: shared confidence gate over (L_small + L_supp).

Independent of AG-LDC v1 and old LC backtrack. All entry points default off
via agent config flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn

from flash_rl.agents.flashSAC.ag_ldc import (
    AGLDCModules,
    QuantileEMA,
    encode_pair,
    frozen_predict,
    residual_energy,
    update_predictor_with_calib,
)
from flash_rl.agents.flashSAC.latent_constraint import (
    FlashSACActorTrunk,
    LatentDynamicsPredictor,
    copy_actor_trunk_to_target,
)


# ---------------------------------------------------------------------------
# EMA helpers
# ---------------------------------------------------------------------------


class RobustScaleEMA:
    """EMA of MAD(A); floor prevents zero/NaN early-scale collapse."""

    def __init__(self, decay: float = 0.01, init: float = 1.0, floor: float = 1e-4):
        self.decay = float(decay)
        self.value = float(init)
        self.floor = float(floor)
        self.n_updates = 0

    def update(self, samples: torch.Tensor) -> float:
        if samples.numel() == 0:
            return max(self.value, self.floor)
        x = samples.detach().float().flatten()
        # Drop non-finite before stats
        x = x[torch.isfinite(x)]
        if x.numel() == 0:
            return max(self.value, self.floor)
        med = x.median()
        mad = (x - med).abs().median()
        scale = max(float(mad.item()), self.floor)
        # Cap single-batch jump (avoid extreme outliers steering EMA)
        if self.n_updates > 0:
            scale = min(scale, max(self.value * 10.0, self.floor * 10.0))
            self.value = (1.0 - self.decay) * self.value + self.decay * scale
        else:
            self.value = scale
        self.n_updates += 1
        return max(self.value, self.floor)


class MedianEMA:
    """EMA of a batch median (e.g. |Q1-Q2|)."""

    def __init__(self, decay: float = 0.01, init: float = 1.0, floor: float = 1e-6):
        self.decay = float(decay)
        self.value = float(init)
        self.floor = float(floor)
        self.n_updates = 0

    def update(self, samples: torch.Tensor) -> float:
        if samples.numel() == 0:
            return max(self.value, self.floor)
        x = samples.detach().float().flatten()
        x = x[torch.isfinite(x)]
        if x.numel() == 0:
            return max(self.value, self.floor)
        med = float(x.median().item())
        med = max(med, self.floor)
        if self.n_updates > 0:
            med = min(med, max(self.value * 10.0, self.floor * 10.0))
            self.value = (1.0 - self.decay) * self.value + self.decay * med
        else:
            self.value = med
        self.n_updates += 1
        return max(self.value, self.floor)


@dataclass
class AGLDCv2State:
    """Running stats for Small gates + Large support radius (v2-only)."""

    adv_scale: RobustScaleEMA = field(default_factory=RobustScaleEMA)
    q_dis_scale: MedianEMA = field(default_factory=MedianEMA)
    r_supp: QuantileEMA = field(default_factory=lambda: QuantileEMA(q=0.6, ema=0.01, init=1e-3))
    actor_update_count: int = 0


@dataclass
class AGLDCv2Modules:
    """Optional latent modules for Large L1 / latent ablation (not needed for Small AWR)."""

    target_trunk: FlashSACActorTrunk
    predictor: LatentDynamicsPredictor
    pred_optimizer: torch.optim.Optimizer
    state: AGLDCv2State


def build_ag_ldc_v2_modules(
    actor_network: nn.Module,
    *,
    num_blocks: int,
    input_dim: int,
    z_dim: int,
    action_dim: int,
    pred_hidden: int,
    pred_lr: float,
    device: torch.device,
    support_quantile: float,
    support_radius_ema_decay: float,
    adv_scale_ema_decay: float,
) -> AGLDCv2Modules:
    trunk = FlashSACActorTrunk(num_blocks=num_blocks, input_dim=input_dim, hidden_dim=z_dim).to(device)
    predictor = LatentDynamicsPredictor(z_dim=z_dim, action_dim=action_dim, hidden_dim=pred_hidden).to(device)
    copy_actor_trunk_to_target(actor_network, trunk)
    trunk.eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    use_fused = device.type == "cuda" and torch.cuda.is_available()
    opt = torch.optim.Adam(predictor.parameters(), lr=pred_lr, fused=use_fused)
    state = AGLDCv2State(
        adv_scale=RobustScaleEMA(decay=adv_scale_ema_decay, init=1.0, floor=1e-4),
        q_dis_scale=MedianEMA(decay=adv_scale_ema_decay, init=1.0, floor=1e-6),
        r_supp=QuantileEMA(q=support_quantile, ema=support_radius_ema_decay, init=1e-3),
    )
    return AGLDCv2Modules(
        target_trunk=trunk,
        predictor=predictor,
        pred_optimizer=opt,
        state=state,
    )


def ag_ldc_v2_enabled(cfg: Any) -> bool:
    return bool(
        getattr(cfg, "enable_ag_ldc_v2_small", False)
        or getattr(cfg, "enable_ag_ldc_v2_large_l1", False)
        or getattr(cfg, "enable_ag_ldc_v2_combined", False)
        or getattr(cfg, "enable_ag_ldc_v2_latent_ablation", False)
    )


def ag_ldc_v2_needs_predictor(cfg: Any) -> bool:
    """Small-only AWR does not need g_φ; Large / Combined / latent ablation do."""
    if getattr(cfg, "enable_ag_ldc_v2_combined", False):
        return True
    if getattr(cfg, "enable_ag_ldc_v2_large_l1", False):
        return True
    if getattr(cfg, "enable_ag_ldc_v2_latent_ablation", False):
        return True
    return False


# ---------------------------------------------------------------------------
# Soft Advantage (entropy-consistent; no softplus reweight — raw A for AWR)
# ---------------------------------------------------------------------------


@torch.no_grad()
def soft_advantage_v2(
    q_buf: torch.Tensor,
    v_soft: torch.Tensor,
    qs_pair: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """A = Q_min(s,a_buf) - V_soft(s). Detached. Also returns |Q1-Q2| if provided."""
    a = q_buf - v_soft
    if qs_pair is not None:
        q1, q2 = qs_pair
        d_q = (q1 - q2).abs()
    else:
        d_q = torch.zeros_like(a)
    finite = torch.isfinite(a)
    a = torch.where(finite, a, torch.zeros_like(a))
    info = {
        "ag_ldc_v2/A_mean": float(a.mean().item()),
        "ag_ldc_v2/A_std": float(a.std(unbiased=False).item()) if a.numel() > 1 else 0.0,
        "ag_ldc_v2/A_median": float(a.median().item()),
        "ag_ldc_v2/A_pos_frac": float((a > 0).float().mean().item()),
        "ag_ldc_v2/Q_disagreement_mean": float(d_q.mean().item()),
        "ag_ldc_v2/Q_disagreement_median": float(d_q.median().item()),
    }
    return a, d_q, info


@torch.no_grad()
def estimate_v_soft(
    actor_network: nn.Module,
    critic_network: nn.Module,
    temperature_net: nn.Module,
    obs: torch.Tensor,
    v_samples: int,
) -> torch.Tensor:
    """MC estimate of V_soft(s) = E_a~π [Q_min(s,a) - α log π(a|s)].

    Actor is evaluated with training=False so UnitBatchNorm running stats are
    not updated (Advantage path must not side-effect the SAC Actor BN buffers).
    Policy sampling remains stochastic via NormalTanhPolicy.rsample; only BN /
    embedder train-mode behavior is frozen.
    """
    net = getattr(actor_network, "_orig_mod", actor_network)
    temp = temperature_net().detach()
    vs = []
    for _ in range(max(int(v_samples), 1)):
        a_s, ainfo = net(obs, training=False)
        qs_s, _ = critic_network(observations=obs, actions=a_s, training=False)
        q_s = torch.minimum(qs_s[0], qs_s[1])
        vs.append(q_s - temp * ainfo["log_prob"])
    return torch.stack(vs, dim=0).mean(dim=0)


# ---------------------------------------------------------------------------
# Confidence gate + AWR weights
# ---------------------------------------------------------------------------


@torch.no_grad()
def confidence_gate(
    advantage: torch.Tensor,
    q_disagreement: torch.Tensor,
    state: AGLDCv2State,
    *,
    adv_confidence_threshold: float,
    q_disagreement_threshold: float,
    min_valid_fraction: float,
    confidence_gate_enabled: bool,
    update_ema: bool = True,
) -> tuple[torch.Tensor, bool, dict[str, float]]:
    """Sample-level c_i ∈ {0,1} and batch gate flag.

    If confidence_gate_enabled is False, c_i = 1[A>0] (still require positive A).
    Batch fails when mean(c) < min_valid_fraction → caller must zero L_small.
    """
    if update_ema:
        state.adv_scale.update(advantage)
        state.q_dis_scale.update(q_disagreement)

    eta = max(state.adv_scale.value, state.adv_scale.floor)
    d_scale = max(state.q_dis_scale.value, state.q_dis_scale.floor)

    if confidence_gate_enabled:
        c_adv = advantage > (float(adv_confidence_threshold) * eta)
        c_q = q_disagreement < (float(q_disagreement_threshold) * d_scale)
        c = (c_adv & c_q).float()
    else:
        c = (advantage > 0).float()

    valid_frac = float(c.mean().item()) if c.numel() else 0.0
    batch_ok = valid_frac >= float(min_valid_fraction)
    info = {
        "ag_ldc_v2/adv_robust_scale": eta,
        "ag_ldc_v2/q_dis_robust_scale": d_scale,
        "ag_ldc_v2/confidence_valid_fraction": valid_frac,
        "ag_ldc_v2/gate_batch_ok": 1.0 if batch_ok else 0.0,
        "ag_ldc_v2/gate_activation_rate": valid_frac if batch_ok else 0.0,
    }
    return c, batch_ok, info


@torch.no_grad()
def awr_weights(
    advantage: torch.Tensor,
    confidence: torch.Tensor,
    eta: float,
    *,
    awr_temperature: float,
    awr_weight_clip: float,
    awr_min_weight: float,
    awr_max_weight: float,
    awr_normalize_weights: bool,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """w = exp(clip(max(A,0)/(η·T+ε), 0, clip)) · c; optional mean-norm over valid."""
    t = max(float(awr_temperature), eps)
    raw = torch.clamp(advantage, min=0.0) / (float(eta) * t + eps)
    raw = raw.clamp(0.0, float(awr_weight_clip))
    w = torch.exp(raw) * confidence
    w = w.clamp(min=float(awr_min_weight), max=float(awr_max_weight))
    # Zero non-confident explicitly
    w = w * confidence

    w_pre = w.clone()
    denom = confidence.sum().clamp_min(1.0)
    if awr_normalize_weights and float(confidence.sum().item()) > 0:
        # Normalize mean over confident samples to 1
        mean_c = (w.sum() / denom).clamp_min(eps)
        w = w / mean_c

    ess = float((w.sum() ** 2 / (w.pow(2).sum().clamp_min(eps))).item()) if w.numel() else 0.0
    bsz = float(w.numel())
    info = {
        "ag_ldc_v2/awr_w_mean_pre": float(w_pre.mean().item()),
        "ag_ldc_v2/awr_w_max_pre": float(w_pre.max().item()) if w_pre.numel() else 0.0,
        "ag_ldc_v2/awr_w_mean": float(w.mean().item()),
        "ag_ldc_v2/awr_w_max": float(w.max().item()) if w.numel() else 0.0,
        "ag_ldc_v2/awr_w_p50": float(w.median().item()) if w.numel() else 0.0,
        "ag_ldc_v2/awr_w_p90": float(torch.quantile(w.float(), 0.9).item()) if w.numel() else 0.0,
        "ag_ldc_v2/awr_ESS": ess,
        "ag_ldc_v2/awr_ESS_frac": ess / max(bsz, 1.0),
        "ag_ldc_v2/awr_valid_frac": float(confidence.mean().item()) if confidence.numel() else 0.0,
    }
    return w, info


# ---------------------------------------------------------------------------
# Large L1 distances
# ---------------------------------------------------------------------------


@torch.no_grad()
def local_neighbor_latents(
    z: torch.Tensor,
    z_tgt: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (mu [B,d], neighbors z' [B,k,d], knn_idx). Self excluded."""
    b = z.shape[0]
    k = min(max(int(k), 1), max(b - 1, 1))
    dist = torch.cdist(z, z)
    dist.fill_diagonal_(float("inf"))
    knn_idx = dist.topk(k, largest=False).indices
    z_n = z_tgt[knn_idx]
    mu = z_n.mean(dim=1)
    return mu, z_n, knn_idx


def support_distances(
    z_hat: torch.Tensor,
    mu: torch.Tensor,
    z_neighbors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """D_mean to centroid, D_min to nearest neighbor, all pairwise neighbor D.

    Units: ||·||^2 / d  (same as residual_energy).
    """
    d_mean = residual_energy(z_hat, mu)
    # z_neighbors: [B,k,d]
    d = float(z_hat.shape[-1])
    diff = z_hat.unsqueeze(1) - z_neighbors
    d_all = (diff ** 2).sum(dim=-1) / d
    d_min = d_all.min(dim=1).values
    return d_mean, d_min, d_all


@torch.no_grad()
def calibrate_support_threshold_v2(
    state: AGLDCv2State,
    z: torch.Tensor,
    z_tgt: torch.Tensor,
    k: int,
    *,
    support_radius_min: float,
    support_radius_max: float,
) -> dict[str, float]:
    """Update R_supp from real next-state distances to local μ (centroid)."""
    mu, _, _ = local_neighbor_latents(z, z_tgt, k)
    d_real = residual_energy(z_tgt, mu)
    # Winsorize extreme calib samples before quantile
    lo = torch.quantile(d_real.float(), 0.05)
    hi = torch.quantile(d_real.float(), 0.95)
    d_clip = d_real.clamp(lo, hi)
    state.r_supp.update(d_clip)
    r = float(state.r_supp.value)
    r = min(max(r, float(support_radius_min)), float(support_radius_max))
    state.r_supp.value = r
    return {
        "ag_ldc_v2/R_supp": r,
        "ag_ldc_v2/D_supp_real_mean": float(d_real.mean().item()),
        "ag_ldc_v2/D_supp_real_p50": float(torch.quantile(d_real.float(), 0.5).item()),
    }


# ---------------------------------------------------------------------------
# Actor log-prob helper
# ---------------------------------------------------------------------------


def actor_log_prob_of_action(
    actor_network: nn.Module,
    obs: torch.Tensor,
    actions: torch.Tensor,
    training: bool = False,
) -> torch.Tensor:
    """Evaluate log π(a|s) for AWR.

    Default training=False: UnitBatchNorm uses running stats without updating
    them, while remaining differentiable w.r.t. Actor parameters. Do not wrap
    in torch.no_grad() — AWR needs grads into the Actor.
    """
    net = getattr(actor_network, "_orig_mod", actor_network)
    return net.log_prob_of_tanh_action(obs, actions, training)


# ---------------------------------------------------------------------------
# Main aux loss
# ---------------------------------------------------------------------------


def compute_actor_aux_loss_v2(
    *,
    actor_network: nn.Module,
    critic_network: nn.Module,
    temperature_net: nn.Module,
    obs: torch.Tensor,
    next_obs: torch.Tensor,
    actions_buf: torch.Tensor,
    actions_pi: torch.Tensor,
    state: AGLDCv2State,
    predictor: Optional[nn.Module] = None,
    target_trunk: Optional[nn.Module] = None,
    # arm flags (resolved by caller from cfg)
    enable_small: bool,
    enable_support: bool,
    enable_latent_ablation: bool,
    gate_support_with_small: bool,
    # Small
    lambda_a: float,
    v_samples: int,
    confidence_gate_enabled: bool,
    adv_confidence_threshold: float,
    q_disagreement_threshold: float,
    min_valid_fraction: float,
    awr_temperature: float,
    awr_weight_clip: float,
    awr_min_weight: float,
    awr_max_weight: float,
    awr_normalize_weights: bool,
    # Large
    lambda_s: float,
    knn_k: int,
    support_distance_mode: str,
    r_supp_floor: float,
    # Latent ablation
    lambda_lat: float,
    beta_max: float,
    # bookkeeping
    update_emas: bool = True,
) -> tuple[torch.Tensor, dict[str, float], dict[str, torch.Tensor]]:
    """Return (aux_loss, info, components) where components hold graph tensors.

    Primary Small loss: −λ_A Σ c w logπ(a_buf|s) / Σ c w.
    Large L1: λ_S mean[ ReLU(D−R)^2 / (R+ε) ] (optionally gated by confidence).
    """
    device = actions_pi.device
    zero = torch.zeros((), device=device)
    info: dict[str, float] = {}
    components: dict[str, torch.Tensor] = {
        "small": zero,
        "support": zero,
        "latent": zero,
    }

    need_adv = enable_small or enable_latent_ablation or (enable_support and gate_support_with_small)
    batch_ok = True
    c = torch.ones(obs.shape[0], device=device)
    w = torch.ones(obs.shape[0], device=device)
    advantage = torch.zeros(obs.shape[0], device=device)

    if need_adv:
        with torch.no_grad():
            qs_buf, _ = critic_network(observations=obs, actions=actions_buf, training=False)
            q1, q2 = qs_buf[0], qs_buf[1]
            q_buf = torch.minimum(q1, q2)
            v_soft = estimate_v_soft(
                actor_network, critic_network, temperature_net, obs, v_samples
            )
            advantage, d_q, ainfo = soft_advantage_v2(q_buf, v_soft, qs_pair=(q1, q2))
            info.update(ainfo)
            c, batch_ok, ginfo = confidence_gate(
                advantage,
                d_q,
                state,
                adv_confidence_threshold=adv_confidence_threshold,
                q_disagreement_threshold=q_disagreement_threshold,
                min_valid_fraction=min_valid_fraction,
                confidence_gate_enabled=confidence_gate_enabled,
                update_ema=update_emas,
            )
            info.update(ginfo)
            w, winfo = awr_weights(
                advantage,
                c,
                state.adv_scale.value,
                awr_temperature=awr_temperature,
                awr_weight_clip=awr_weight_clip,
                awr_min_weight=awr_min_weight,
                awr_max_weight=awr_max_weight,
                awr_normalize_weights=awr_normalize_weights,
            )
            info.update(winfo)

    # ----- Small AWR (log-π) -----
    l_small = zero
    if enable_small:
        if not batch_ok:
            info["ag_ldc_v2/L_small"] = 0.0
            info["ag_ldc_v2/small_active"] = 0.0
        else:
            # Gradients through log π(a_buf|s) into Actor only.
            # training=False: no BN running-stat updates (SAC train path unchanged).
            # Detach buffer actions: AWR targets are constants (no grad into replay actions).
            logp = actor_log_prob_of_action(
                actor_network, obs, actions_buf.detach(), training=False
            )
            cw = (c * w).detach()
            denom = cw.sum().clamp_min(1e-8)
            l_small = -(cw * logp).sum() / denom
            l_small = float(lambda_a) * l_small
            components["small"] = l_small
            info["ag_ldc_v2/L_small"] = float(l_small.detach().item())
            info["ag_ldc_v2/small_active"] = 1.0
            info["ag_ldc_v2/logp_buf_mean"] = float(logp.detach().mean().item())

    # ----- Large L1 support / optional latent ablation need encodings -----
    l_supp = zero
    l_lat = zero
    need_latent = enable_support or enable_latent_ablation
    if need_latent:
        if predictor is None or target_trunk is None:
            raise RuntimeError("AG-LDC v2 Large/latent ablation requires predictor modules")
        with torch.no_grad():
            z, z_tgt = encode_pair(actor_network, target_trunk, obs, next_obs)
            mu, z_n, _ = local_neighbor_latents(z, z_tgt, knn_k)

        z_hat_pi = frozen_predict(predictor, z.detach(), actions_pi)
        d_mean, d_min, d_all = support_distances(z_hat_pi, mu.detach(), z_n.detach())
        info["ag_ldc_v2/D_mean"] = float(d_mean.detach().mean().item())
        info["ag_ldc_v2/D_min"] = float(d_min.detach().mean().item())
        info["ag_ldc_v2/D_nbr_p50"] = float(torch.quantile(d_all.detach().float(), 0.5).item())
        info["ag_ldc_v2/D_nbr_p90"] = float(torch.quantile(d_all.detach().float(), 0.9).item())

        if enable_support:
            support_active = True
            if gate_support_with_small:
                support_active = batch_ok
            if not support_active:
                info["ag_ldc_v2/L_supp"] = 0.0
                info["ag_ldc_v2/support_active"] = 0.0
                info["ag_ldc_v2/support_violation_rate"] = 0.0
                info["ag_ldc_v2/R_supp"] = float(state.r_supp.value)
            else:
                mode = str(support_distance_mode).lower()
                d_use = d_min if mode == "min" else d_mean
                thr = max(float(state.r_supp.value), float(r_supp_floor))
                # Scale-invariant asymmetric penalty; grads → z_hat_pi → a_π → Actor
                l_supp = torch.relu(d_use - thr).pow(2) / (thr + 1e-8)
                if gate_support_with_small:
                    # Only penalize confident samples (design Combined coupling)
                    cw = (c * w).detach()
                    denom = cw.sum().clamp_min(1e-8)
                    l_supp = (cw * l_supp).sum() / denom
                else:
                    l_supp = l_supp.mean()
                l_supp = float(lambda_s) * l_supp
                components["support"] = l_supp
                info["ag_ldc_v2/L_supp"] = float(l_supp.detach().item())
                info["ag_ldc_v2/support_active"] = 1.0
                info["ag_ldc_v2/R_supp"] = thr
                info["ag_ldc_v2/support_violation_rate"] = float(
                    (d_use.detach() > thr).float().mean().item()
                )
                info["ag_ldc_v2/support_distance_mode"] = 0.0 if mode != "min" else 1.0

        if enable_latent_ablation:
            if not batch_ok:
                info["ag_ldc_v2/L_latent"] = 0.0
                info["ag_ldc_v2/beta_mean"] = 0.0
            else:
                with torch.no_grad():
                    eta = max(state.adv_scale.value, 1e-4)
                    a_pos = torch.clamp(advantage, min=0.0) / (eta + 1e-8)
                    beta_i = float(beta_max) * a_pos.clamp(0.0, 1.0) * c
                    # Local mean Δz direction (non-unitized magnitude via beta_i)
                    delta = (z_n.mean(dim=1) - z)  # toward local next mean
                    norms = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    d_hat = delta / norms
                    z_star = z + beta_i.unsqueeze(-1) * d_hat
                l_lat = residual_energy(z_hat_pi, z_star.detach())
                cw = (c * w).detach()
                denom = cw.sum().clamp_min(1e-8)
                l_lat = (cw * l_lat).sum() / denom
                l_lat = float(lambda_lat) * l_lat
                components["latent"] = l_lat
                info["ag_ldc_v2/L_latent"] = float(l_lat.detach().item())
                info["ag_ldc_v2/beta_mean"] = float(beta_i.mean().item())
                info["ag_ldc_v2/beta_max_used"] = float(beta_i.max().item())
                info["ag_ldc_v2/beta_frac_pos"] = float((beta_i > 0).float().mean().item())

    aux = components["small"] + components["support"] + components["latent"]
    info["ag_ldc_v2/L_aux"] = float(aux.detach().item()) if aux.numel() else 0.0
    return aux, info, components


# ---------------------------------------------------------------------------
# Gradient diagnostics (low-frequency)
# ---------------------------------------------------------------------------


def actor_grad_diagnostics(
    actor_network: nn.Module,
    sac_loss: torch.Tensor,
    components: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compute grad norms and cosines for SAC vs Small/Large. Call sparsely."""
    net = getattr(actor_network, "_orig_mod", actor_network)
    params = [p for p in net.parameters() if p.requires_grad]
    if not params:
        return {}

    def _grad(loss: torch.Tensor) -> list[Optional[torch.Tensor]]:
        if loss is None or (isinstance(loss, torch.Tensor) and float(loss.detach().abs().item()) == 0.0):
            return [None] * len(params)
        # Ensure loss participates in graph
        if not loss.requires_grad:
            return [None] * len(params)
        gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return list(gs)

    g_sac = _grad(sac_loss)
    g_small = _grad(components.get("small", torch.zeros(())))
    g_large = _grad(components.get("support", torch.zeros(())))

    def _norm(gs: list[Optional[torch.Tensor]]) -> float:
        s = 0.0
        for g in gs:
            if g is not None:
                s += float(g.detach().pow(2).sum().item())
        return s ** 0.5

    def _cos(
        a: list[Optional[torch.Tensor]], b: list[Optional[torch.Tensor]]
    ) -> float:
        dot = 0.0
        na = 0.0
        nb = 0.0
        for ga, gb in zip(a, b):
            if ga is None or gb is None:
                continue
            ga_ = ga.detach().flatten()
            gb_ = gb.detach().flatten()
            dot += float((ga_ * gb_).sum().item())
            na += float(ga_.pow(2).sum().item())
            nb += float(gb_.pow(2).sum().item())
        denom = (na ** 0.5) * (nb ** 0.5)
        if denom < 1e-12:
            return 0.0
        return dot / denom

    n_sac = _norm(g_sac)
    n_small = _norm(g_small)
    n_large = _norm(g_large)
    # Aux = small + large (latent folded into "aux" if present)
    g_lat = _grad(components.get("latent", torch.zeros(())))
    n_lat = _norm(g_lat)
    n_aux = (n_small ** 2 + n_large ** 2 + n_lat ** 2) ** 0.5

    return {
        "ag_ldc_v2/grad_norm_sac": n_sac,
        "ag_ldc_v2/grad_norm_small": n_small,
        "ag_ldc_v2/grad_norm_large": n_large,
        "ag_ldc_v2/grad_norm_latent": n_lat,
        "ag_ldc_v2/grad_norm_aux": n_aux,
        "ag_ldc_v2/grad_cos_small_sac": _cos(g_small, g_sac),
        "ag_ldc_v2/grad_cos_large_sac": _cos(g_large, g_sac),
        "ag_ldc_v2/grad_cos_small_large": _cos(g_small, g_large),
        "ag_ldc_v2/grad_ratio_aux_sac": n_aux / max(n_sac, 1e-12),
    }


def update_predictor_v2(
    *,
    actor_network: nn.Module,
    mods: AGLDCv2Modules,
    obs: torch.Tensor,
    actions: torch.Tensor,
    next_obs: torch.Tensor,
    ema_tau: float,
) -> dict[str, float]:
    """Train g_φ on real transitions; EMA-update target trunk. Mirrors v1 calib path."""
    # Reuse v1 predictor update by wrapping modules (r_res unused for L1 arms)
    wrap = AGLDCModules(
        target_trunk=mods.target_trunk,
        predictor=mods.predictor,
        pred_optimizer=mods.pred_optimizer,
        r_res=QuantileEMA(q=0.9, ema=0.01, init=1e-3),
        r_supp=mods.state.r_supp,
    )
    info = update_predictor_with_calib(
        actor_network=actor_network,
        mods=wrap,
        obs=obs,
        actions=actions,
        next_obs=next_obs,
        ema_tau=ema_tau,
    )
    return {k.replace("ag_ldc/", "ag_ldc_v2/"): v for k, v in info.items()}

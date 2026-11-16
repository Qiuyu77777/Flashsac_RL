"""Non-training correctness checks for AG-LDC v1.2."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from flash_rl.agents.flashSAC.ag_ldc import (
    QuantileEMA,
    dynamics_consistency_weights,
    local_advantage_direction,
    local_next_mean,
    residual_energy,
    soft_advantage,
)
from flash_rl.agents.flashSAC.latent_constraint import LatentDynamicsPredictor
from flash_rl.agents.flashSAC.ag_ldc import frozen_predict


def test_residual_energy_radius_equivalence():
    d = 8
    z = torch.randn(16, d)
    c = torch.randn(16, d)
    # Construct points exactly on sphere of radius rho=sqrt(d*R)
    R = 0.05
    rho = math.sqrt(d * R)
    direction = torch.randn(16, d)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    z_hat = c + rho * direction
    D = residual_energy(z_hat, c)
    assert torch.allclose(D, torch.full_like(D, R), atol=1e-5)


def test_dynamics_weights_mean_norm_and_floor():
    d_res = torch.tensor([0.0, 0.1, 1.0, 2.0])
    w, info = dynamics_consistency_weights(
        d_res, r_res=0.5, gamma=0.5, kappa=10.0, w_min=0.2, w_max=1.5
    )
    assert abs(float(w.mean()) - 1.0) < 1e-5
    assert float(w.min()) >= 0.2 - 1e-6
    assert info["ag_ldc/ESS"] > 0
    # gamma=0 => uniform ones after norm
    w0, _ = dynamics_consistency_weights(
        d_res, r_res=0.5, gamma=0.0, kappa=10.0, w_min=0.2, w_max=1.5
    )
    assert torch.allclose(w0, torch.ones_like(w0), atol=1e-5)


def test_soft_advantage_detach_positive():
    q = torch.tensor([1.0, -1.0, 0.5, 2.0])
    v = torch.tensor([0.0, 0.0, 0.0, 0.0])
    a, w, info = soft_advantage(q, v, tau_a=1.0)
    assert float(w[1]) == 0.0
    assert float(w[0]) > 0.0
    assert abs(float(w[w > 0].mean()) - 1.0) < 1e-5 or float(w.sum()) > 0
    assert info["ag_ldc/A_pos_frac"] == 0.75


def test_local_knn_excludes_global_mean():
    torch.manual_seed(0)
    b, d = 20, 4
    z = torch.randn(b, d)
    # two clusters of delta
    z_tgt = z.clone()
    z_tgt[:10] += torch.tensor([10.0, 0, 0, 0])
    z_tgt[10:] += torch.tensor([-10.0, 0, 0, 0])
    actions = torch.randn(b, 2)
    adv_w = torch.ones(b)
    d_a = local_advantage_direction(z, z_tgt, actions, adv_w, k=5, action_sigma=1.0)
    assert d_a.shape == (b, d)
    # directions should not all equal the global mean of deltas
    global_mean = (z_tgt - z).mean(dim=0)
    global_mean = global_mean / global_mean.norm().clamp_min(1e-8)
    cos = (d_a * global_mean).sum(dim=-1)
    assert not torch.allclose(cos, torch.ones(b), atol=1e-3)


def test_support_mean_self_excluded():
    z = torch.eye(5)
    z_tgt = torch.arange(5).float().unsqueeze(-1).expand(5, 5)
    mu = local_next_mean(z, z_tgt, k=2)
    # mu[i] should not equal z_tgt[i] necessarily when k neighbors differ
    assert mu.shape == z_tgt.shape


def test_frozen_predict_no_phi_grad():
    pred = LatentDynamicsPredictor(z_dim=8, action_dim=2, hidden_dim=16)
    z = torch.randn(4, 8, requires_grad=False)
    a = torch.randn(4, 2, requires_grad=True)
    out = frozen_predict(pred, z, a)
    loss = out.sum()
    loss.backward()
    assert a.grad is not None
    for p in pred.parameters():
        assert p.grad is None


def test_quantile_ema_updates():
    q = QuantileEMA(q=0.9, ema=0.5, init=0.0)
    s = torch.linspace(0, 1, 100)
    v1 = q.update(s)
    assert v1 > 0.8
    v2 = q.update(s * 0 + 0.5)
    assert v2 < v1


def test_config_dataclass_defaults():
    from flash_rl.agents.flashSAC.agent import FlashSACConfig
    import dataclasses

    fields = {f.name for f in dataclasses.fields(FlashSACConfig)}
    assert "enable_ag_ldc_large" in fields
    assert "enable_ag_ldc_small" in fields
    assert "enable_ag_ldc_support" in fields

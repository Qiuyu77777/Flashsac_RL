"""Tests for SDER / LCER ζ-replacement explorers."""

from __future__ import annotations

import torch

from flash_rl.agents.flashSAC.network import FlashSACActor
from flash_rl.agents.flashSAC.rollout_explore import build_rollout_explore_controller
from flash_rl.agents.flashSAC.rollout_explore.lcer import LCERExplorer
from flash_rl.agents.flashSAC.rollout_explore.sder import SDERExplorer


class _Cfg:
    def __init__(self, method: str, **kw):
        self.rollout_explore_method = method
        self.actor_hidden_dim = 32
        for k, v in kw.items():
            setattr(self, k, v)


def test_sder_replaces_zeta_and_bounded():
    device = torch.device("cpu")
    actor = FlashSACActor(1, 17, 32, 6)
    ctrl = SDERExplorer(action_dim=6, hidden_dim=32, device=device, refresh_period=4)
    assert ctrl.replaces_zeta
    obs = torch.randn(2, 17)
    x = actor.encode(obs, training=False)
    mean, std = actor.get_mean_and_std(obs, training=False)
    a, s = ctrl.apply_replace(
        features=x, mean=mean, std=std, temperature=1.0, actor=type("A", (), {"network": actor})(), device=device
    )
    assert a.shape == (2, 6)
    assert a.abs().max() <= 1.0 + 1e-5
    assert "rollout_explore/noise_rms_mean" in s
    assert s["rollout_explore/method_sder"] == 1.0


def test_lcer_offdiag_covariance_signal():
    device = torch.device("cpu")
    actor = FlashSACActor(1, 17, 32, 6)
    ctrl = LCERExplorer(action_dim=6, hidden_dim=32, device=device, alpha=0.25, refresh_period=4)
    assert ctrl.replaces_zeta
    wrapper = type("A", (), {"network": actor})()
    # Several steps to accumulate tracker
    for _ in range(8):
        obs = torch.randn(8, 17)
        x = actor.encode(obs, training=False)
        mean, std = actor.get_mean_and_std(obs, training=False)
        a, s = ctrl.apply_replace(
            features=x, mean=mean, std=std, temperature=1.0, actor=wrapper, device=device
        )
    assert a.shape[-1] == 6
    assert "rollout_explore/noise_cov_offdiag_ratio" in s
    assert s["rollout_explore/method_lcer"] == 1.0


def test_factory_sder_lcer():
    device = torch.device("cpu")
    actor = FlashSACActor(1, 17, 32, 6)
    for m in ("rollout_sder", "rollout_lcer"):
        ctrl = build_rollout_explore_controller(
            _Cfg(m), action_dim=6, device=device, actor_module=actor, hidden_dim=32
        )
        assert ctrl is not None
        assert ctrl.replaces_zeta
        st = ctrl.state_dict()
        ctrl.load_state_dict(st)


def test_refresh_period_resamples_P():
    device = torch.device("cpu")
    ctrl = SDERExplorer(action_dim=6, hidden_dim=32, device=device, refresh_period=2)
    p0 = ctrl._P_a.clone()
    actor = FlashSACActor(1, 17, 32, 6)
    wrapper = type("A", (), {"network": actor})()
    obs = torch.randn(1, 17)
    x = actor.encode(obs, training=False)
    mean, std = actor.get_mean_and_std(obs, training=False)
    ctrl.apply_replace(features=x, mean=mean, std=std, temperature=1.0, actor=wrapper, device=device)
    assert torch.allclose(p0, ctrl._P_a)
    ctrl.apply_replace(features=x, mean=mean, std=std, temperature=1.0, actor=wrapper, device=device)
    # after 2 steps, refreshed
    assert not torch.allclose(p0, ctrl._P_a)

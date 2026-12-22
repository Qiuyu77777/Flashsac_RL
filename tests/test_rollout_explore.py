"""Unit / interface tests for rollout exploration (innovation 3 rewrite)."""

from __future__ import annotations

import copy

import torch

from flash_rl.agents.flashSAC.network import FlashSACActor, FlashSACDoubleCritic
from flash_rl.agents.flashSAC.rollout_explore import build_rollout_explore_controller
from flash_rl.agents.flashSAC.rollout_explore.parameter_noise import ParameterNoiseExplorer
from flash_rl.agents.flashSAC.rollout_explore.q_uncertainty import QUncertaintyExplorer
from flash_rl.agents.flashSAC.rollout_explore.return_feedback import ReturnFeedbackExplorer
from flash_rl.agents.flashSAC.rollout_explore.tce import TCEExplorer


class _Cfg:
    def __init__(self, method: str, **kw):
        self.rollout_explore_method = method
        for k, v in kw.items():
            setattr(self, k, v)


def _actor(obs_dim=17, act_dim=6):
    return FlashSACActor(num_blocks=1, input_dim=obs_dim, hidden_dim=32, action_dim=act_dim)


def _critic(obs_dim=17, act_dim=6):
    return FlashSACDoubleCritic(
        num_blocks=1, input_dim=obs_dim + act_dim, hidden_dim=32, num_bins=21, min_v=-5.0, max_v=5.0, num_qs=2
    )


def test_factory_none():
    assert build_rollout_explore_controller(_Cfg("none"), action_dim=6, device=torch.device("cpu")) is None


def test_tce_bounded_and_episode_resample():
    device = torch.device("cpu")
    ctrl = TCEExplorer(action_dim=6, num_basis=4, noise_scale=0.2, max_pre_tanh=0.3, device=device)
    obs = torch.zeros(1, 17)
    mean = torch.zeros(1, 6)
    std = torch.ones(1, 6)
    noise = torch.randn(1, 6)
    base = torch.tanh(mean + std * noise)
    a1, s1 = ctrl.apply(
        baseline_actions=base,
        observations=obs,
        mean=mean,
        std=std,
        noise=noise,
        temperature=1.0,
        actor=None,
        critic=None,
        prev_transition={"reward": 1.0, "terminated": False, "truncated": False},
        device=device,
    )
    assert a1.shape == base.shape
    assert a1.abs().max() <= 1.0 + 1e-5
    assert "rollout_explore/temporal_noise_norm" in s1
    w0 = ctrl._w.clone()
    ctrl.apply(
        baseline_actions=base,
        observations=obs,
        mean=mean,
        std=std,
        noise=noise,
        temperature=1.0,
        actor=None,
        critic=None,
        prev_transition={"reward": 1.0, "terminated": True, "truncated": False},
        device=device,
    )
    assert not torch.allclose(w0, ctrl._w)


def test_parameter_noise_does_not_touch_source_actor():
    device = torch.device("cpu")
    actor = _actor()
    clean = copy.deepcopy(actor.state_dict())
    ctrl = ParameterNoiseExplorer(actor_module=actor, device=device, initial_stddev=0.1)
    obs = torch.randn(2, 17)
    mean, std = actor.get_mean_and_std(obs, training=False)
    noise = torch.randn_like(mean)
    base = torch.tanh(mean + std * noise)
    a, s = ctrl.apply(
        baseline_actions=base,
        observations=obs,
        mean=mean,
        std=std,
        noise=noise,
        temperature=1.0,
        actor=type("A", (), {"network": actor})(),
        critic=None,
        prev_transition={"reward": 0.0, "terminated": False, "truncated": False},
        device=device,
    )
    assert a.shape == base.shape
    for k, v in actor.state_dict().items():
        assert torch.allclose(v, clean[k]), k
    assert "rollout_explore/parameter_noise_scale" in s


def test_q_uncertainty_uses_expectation_disagreement():
    device = torch.device("cpu")
    crit = _critic()
    ctrl = QUncertaintyExplorer(device=device, base_scale=0.1, scale_min=0.02, scale_max=0.4)
    obs = torch.randn(4, 17)
    act = torch.tanh(torch.randn(4, 6))
    mean = torch.zeros(4, 6)
    std = torch.ones(4, 6)
    noise = torch.randn(4, 6)
    a, s = ctrl.apply(
        baseline_actions=act,
        observations=obs,
        mean=mean,
        std=std,
        noise=noise,
        temperature=1.0,
        actor=None,
        critic=type("C", (), {"network": crit})(),
        prev_transition={"reward": 0.1, "terminated": False, "truncated": False},
        device=device,
    )
    assert a.shape == act.shape
    assert s["rollout_explore/exploration_scale"] >= 0.02 - 1e-8
    assert s["rollout_explore/exploration_scale"] <= 0.4 + 1e-8
    assert "rollout_explore/q1_q2_disagreement" in s


def test_return_feedback_hysteresis_no_single_ep_jump():
    device = torch.device("cpu")
    ctrl = ReturnFeedbackExplorer(
        scale_init=0.12,
        max_rel_change=0.05,
        hysteresis=3,
        improve_eps=10.0,
        device=device,
    )
    obs = torch.zeros(1, 17)
    mean = torch.zeros(1, 6)
    std = torch.ones(1, 6)
    noise = torch.zeros(1, 6)
    base = torch.tanh(mean)
    s0 = ctrl._scale
    # One finished episode should not move scale (hysteresis=3)
    ctrl.apply(
        baseline_actions=base,
        observations=obs,
        mean=mean,
        std=std,
        noise=noise,
        temperature=1.0,
        actor=None,
        critic=None,
        prev_transition={"reward": 200.0, "terminated": True, "truncated": False},
        device=device,
    )
    assert abs(ctrl._scale - s0) < 1e-9


def test_state_dict_roundtrip_all():
    device = torch.device("cpu")
    actor = _actor()
    for method, kwargs in [
        ("rollout_tce", {}),
        ("rollout_parameter_noise", {"actor_module": actor}),
        ("rollout_q_uncertainty", {}),
        ("rollout_return_feedback", {}),
    ]:
        cfg = _Cfg(method)
        ctrl = build_rollout_explore_controller(
            cfg, action_dim=6, device=device, actor_module=actor if "parameter" in method else None
        )
        assert ctrl is not None
        st = ctrl.state_dict()
        ctrl.load_state_dict(st)

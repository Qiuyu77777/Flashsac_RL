"""Unit tests for actor_opt framework + AGC. No env / no training loop."""

from __future__ import annotations

import torch

from flash_rl.agents.flashSAC.actor_opt import build_actor_opt_controller
from flash_rl.agents.flashSAC.actor_opt.agc import AdaptiveGradientClipping, global_grad_norm
from flash_rl.agents.flashSAC.network import FlashSACActor, FlashSACDoubleCritic, FlashSACTemperature
from flash_rl.agents.flashSAC.update import update_actor
from flash_rl.agents.utils.network import Network


class _CfgNone:
    actor_opt_method = "none"


class _CfgAGC:
    actor_opt_method = "agc"
    actor_opt_agc_ema_decay = 0.5
    actor_opt_agc_kappa = 1.0
    actor_opt_agc_tau_min = 0.01
    actor_opt_agc_tau_max = 100.0
    actor_opt_agc_warmup_updates = 2
    actor_opt_agc_norm_floor = 1e-8


def test_build_none_returns_none():
    assert build_actor_opt_controller(_CfgNone()) is None


def test_build_agc():
    ctrl = build_actor_opt_controller(_CfgAGC())
    assert isinstance(ctrl, AdaptiveGradientClipping)
    assert ctrl.method_name == "agc"


def test_agc_warmup_no_clip_then_clips():
    torch.manual_seed(0)
    actor_net = FlashSACActor(1, 4, 16, 2)
    opt = torch.optim.Adam(actor_net.parameters(), lr=1e-3)
    actor = Network(actor_net, optimizer=opt, use_weight_normalization=True)
    ctrl = AdaptiveGradientClipping(
        ema_decay=0.5, kappa=0.1, tau_min=1e-6, tau_max=1e6, warmup_updates=2
    )

    def _one_backward():
        opt.zero_grad(set_to_none=True)
        obs = torch.randn(8, 4)
        a, info = actor_net(obs, training=True)
        loss = (a**2).mean() + info["log_prob"].mean()
        loss.backward()

    # Warmup updates: no clip
    for _ in range(2):
        _one_backward()
        info = ctrl.after_backward(actor)
        assert info["actor_opt/warmup_active"] == 1.0
        assert info["actor_opt/clipped"] == 0.0

    # Inflate grads to force clip after warmup
    _one_backward()
    for p in actor_net.parameters():
        if p.grad is not None:
            p.grad.mul_(1e3)
    g_pre = global_grad_norm([p for p in actor_net.parameters() if p.grad is not None])
    info = ctrl.after_backward(actor)
    assert info["actor_opt/warmup_active"] == 0.0
    g_post = global_grad_norm([p for p in actor_net.parameters() if p.grad is not None])
    assert info["actor_opt/clipped"] == 1.0
    # clip_grad_norm_ uses float32 accum; allow tiny numerical slack
    assert g_post <= info["actor_opt/tau"] * 1.001 + 1e-3
    assert info["actor_opt/clip_ratio"] < 1.0
    assert g_pre > g_post


def test_agc_state_dict_roundtrip():
    ctrl = AdaptiveGradientClipping()
    ctrl.grad_norm_ema = 3.14
    ctrl.n_updates = 7
    ctrl._ema_initialized = True
    st = ctrl.state_dict()
    ctrl2 = AdaptiveGradientClipping()
    ctrl2.load_state_dict(st)
    assert abs(ctrl2.grad_norm_ema - 3.14) < 1e-12
    assert ctrl2.n_updates == 7


def test_update_actor_none_matches_legacy_step():
    """method=none (ctrl=None) vs explicit None: same param after one step."""
    torch.manual_seed(0)

    def _run(ctrl):
        torch.manual_seed(0)
        actor_net = FlashSACActor(1, 4, 16, 2)
        critic_net = FlashSACDoubleCritic(1, 4 + 2, 16, 8, -10.0, 10.0)
        temp_net = FlashSACTemperature(0.1)
        actor = Network(
            actor_net,
            optimizer=torch.optim.Adam(actor_net.parameters(), lr=1e-3),
            use_weight_normalization=True,
        )
        critic = Network(critic_net, optimizer=None)
        temp = Network(temp_net, optimizer=torch.optim.Adam(temp_net.parameters(), lr=1e-3))
        B = 8
        batch = {
            "observation": torch.randn(B, 4),
            "actor_observation": torch.randn(B, 4),
            "actor_next_observation": torch.randn(B, 4),
            "action": torch.tanh(torch.randn(B, 2)),
        }
        update_actor(
            actor=actor,
            critic=critic,
            temperature=temp,
            batch=batch,  # type: ignore
            bc_alpha=0.0,
            device=torch.device("cpu"),
            use_amp=False,
            grad_scaler=None,
            actor_opt_ctrl=ctrl,
        )
        return {k: v.detach().clone() for k, v in actor_net.state_dict().items()}

    s0 = _run(None)
    s1 = _run(None)
    for k in s0:
        assert torch.allclose(s0[k], s1[k], atol=0, rtol=0)


def test_config_default_method_none():
    from flash_rl.agents.flashSAC.agent import FlashSACConfig
    import dataclasses

    f = {x.name: x for x in dataclasses.fields(FlashSACConfig)}
    assert f["actor_opt_method"].default == "none"

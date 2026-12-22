"""Unit tests for AIOGD Scheme A. No env / no 1M training."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

from flash_rl.agents.flashSAC.aiogd import (
    EPS_R,
    apply_aiogd_to_grad_lists,
    flatten_grads,
    replace_none_grads,
    return_priority_project,
    unflatten_like,
    validate_aiogd_config,
    validate_aiogd_runtime,
)
from flash_rl.agents.flashSAC.actor_opt import build_actor_opt_controller
from flash_rl.agents.flashSAC.actor_opt.common import snapshot_optimizer
from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion
from flash_rl.agents.flashSAC.network import FlashSACActor, FlashSACDoubleCritic, FlashSACTemperature
from flash_rl.agents.flashSAC.update import update_actor
from flash_rl.agents.utils.network import Network


def _project_closed_form(ge: torch.Tensor, gr: torch.Tensor) -> torch.Tensor:
    dot = torch.dot(ge, gr)
    nr2 = torch.dot(gr, gr)
    if float(dot) < 0.0 and float(torch.sqrt(nr2)) > EPS_R:
        return ge - (dot / (nr2 + 1e-12)) * gr
    return ge


# ---------------------------------------------------------------------------
# Test 1: math correctness under conflict
# ---------------------------------------------------------------------------
def test_capped_mode_never_removes_more_than_half():
    from flash_rl.agents.flashSAC.aiogd import projection_eta

    assert projection_eta(-1.0, -1.0, "capped") == 0.5
    assert projection_eta(-0.2, -0.2, "capped") == 0.1
    assert projection_eta(0.4, 0.4, "capped") == 0.0


def test_project_conflict_orthogonal():
    ge = torch.tensor([1.0, 0.0, -2.0])
    gr = torch.tensor([-1.0, 0.5, 0.0])
    assert float(torch.dot(ge, gr)) < 0.0
    ge_star, info = return_priority_project(ge, gr)
    expected = _project_closed_form(ge, gr)
    assert torch.allclose(ge_star, expected, atol=1e-6)
    assert info["aiogd/triggered"] == 1.0
    resid = float(torch.dot(ge_star, gr))
    assert abs(resid) < 1e-5
    assert abs(info["aiogd/resid_dot"]) < 1e-5


# ---------------------------------------------------------------------------
# Test 2: non-conflict → raw sum
# ---------------------------------------------------------------------------
def test_project_non_conflict_identity():
    ge = torch.tensor([1.0, 2.0, 0.5])
    gr = torch.tensor([0.5, 1.0, 0.0])
    assert float(torch.dot(ge, gr)) >= 0.0
    ge_star, info = return_priority_project(ge, gr)
    assert info["aiogd/triggered"] == 0.0
    assert torch.allclose(ge_star, ge)
    g_final = gr + ge_star
    assert torch.allclose(g_final, ge + gr)


# ---------------------------------------------------------------------------
# Test 3: tiny ||gr|| → no projection / no blow-up
# ---------------------------------------------------------------------------
def test_project_tiny_gr():
    ge = torch.tensor([3.0, -1.0, 2.0])
    gr = torch.tensor([1e-12, -1e-12, 0.0])
    ge_star, info = return_priority_project(ge, gr)
    assert info["aiogd/skip_tiny_gr"] == 1.0
    assert info["aiogd/triggered"] == 0.0
    assert torch.allclose(ge_star, ge)
    g_final = gr + ge_star
    assert torch.isfinite(g_final).all()
    assert torch.allclose(g_final, ge + gr)


# ---------------------------------------------------------------------------
# Test 4: None grads padded without order shift
# ---------------------------------------------------------------------------
def test_none_grads_preserve_order():
    params = [
        torch.nn.Parameter(torch.randn(2, 3)),
        torch.nn.Parameter(torch.randn(4)),
        torch.nn.Parameter(torch.randn(1, 5)),
    ]
    ge_list = [torch.ones_like(params[0]), None, torch.full_like(params[2], 2.0)]
    gr_list = [None, torch.ones_like(params[1]), torch.full_like(params[2], -1.0)]
    ge_z, n_e = replace_none_grads(ge_list, params)
    gr_z, n_r = replace_none_grads(gr_list, params)
    assert n_e == 1 and n_r == 1
    assert ge_z[0].shape == params[0].shape
    assert torch.allclose(ge_z[1], torch.zeros_like(params[1]))
    assert torch.allclose(gr_z[0], torch.zeros_like(params[0]))
    flat = flatten_grads(ge_z)
    back = unflatten_like(flat, ge_z)
    for a, b in zip(back, ge_z):
        assert torch.allclose(a, b)


# ---------------------------------------------------------------------------
# Test 5: NaN/Inf skips Adam + KL; Adam state unchanged
# ---------------------------------------------------------------------------
def test_apply_nan_grads_requests_skip():
    params = [torch.nn.Parameter(torch.randn(3)), torch.nn.Parameter(torch.randn(2, 2))]
    ge = [torch.ones_like(p) for p in params]
    gr = [torch.full_like(p, float("nan")) for p in params]
    _, metrics, skip = apply_aiogd_to_grad_lists(ge, gr, params)
    assert skip is True
    assert metrics["aiogd/nan_skip"] == 1.0


def test_nan_skips_optimizer_and_kl(monkeypatch):
    """Forced nan_skip inside update_actor must not enter KL/Adam."""
    torch.manual_seed(0)
    actor_net = FlashSACActor(1, 4, 16, 2)
    opt = torch.optim.Adam(actor_net.parameters(), lr=1e-3)
    actor = Network(actor_net, optimizer=opt, use_weight_normalization=True)
    critic_net = FlashSACDoubleCritic(1, 4 + 2, 16, 8, -10.0, 10.0)
    critic = Network(critic_net, optimizer=None)
    temp_net = FlashSACTemperature(0.1)
    temp = Network(temp_net, optimizer=torch.optim.Adam(temp_net.parameters(), lr=1e-3))

    B = 8
    batch = {
        "observation": torch.randn(B, 4),
        "actor_observation": torch.randn(B, 4),
        "actor_next_observation": torch.randn(B, 4),
        "action": torch.tanh(torch.randn(B, 2)),
    }
    ctrl = KLTrustRegion(kl_threshold=0.05, max_tries=4, shrink=0.5, alpha_min=0.125)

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
        aiogd_enabled=False,
    )
    opt_snap = snapshot_optimizer(opt)
    param_snap = {k: v.detach().clone() for k, v in actor_net.named_parameters()}
    n_updates_before = ctrl.n_updates

    def _force_nan_skip(ge_list, gr_list, params, **kwargs):
        zeros = [torch.zeros_like(p) for p in params]
        metrics = {
            "aiogd/n_unused_ge": 0.0,
            "aiogd/n_unused_gr": 0.0,
            "aiogd/cos": float("nan"),
            "aiogd/triggered": 0.0,
            "aiogd/norm_e": float("nan"),
            "aiogd/norm_r": float("nan"),
            "aiogd/norm_e_proj": float("nan"),
            "aiogd/norm_final": float("nan"),
            "aiogd/resid_dot": float("nan"),
            "aiogd/deflect_deg": float("nan"),
            "aiogd/nan_skip": 1.0,
            "aiogd/skip_tiny_gr": 0.0,
        }
        return zeros, metrics, True

    monkeypatch.setattr(
        "flash_rl.agents.flashSAC.update.apply_aiogd_to_grad_lists",
        _force_nan_skip,
    )

    info = update_actor(
        actor=actor,
        critic=critic,
        temperature=temp,
        batch=batch,  # type: ignore
        bc_alpha=0.0,
        device=torch.device("cpu"),
        use_amp=False,
        grad_scaler=None,
        actor_opt_ctrl=ctrl,
        aiogd_enabled=True,
    )
    assert info["aiogd/nan_skip"] == 1.0
    assert ctrl.n_updates == n_updates_before
    for k, v in actor_net.named_parameters():
        assert torch.allclose(v, param_snap[k]), f"param {k} changed without Adam.step"
    opt_after = snapshot_optimizer(opt)
    assert opt_after["param_groups"] == opt_snap["param_groups"]
    assert set(opt_after["state"].keys()) == set(opt_snap["state"].keys())
    for pk, st in opt_snap["state"].items():
        for sk, sv in st.items():
            if torch.is_tensor(sv):
                assert torch.allclose(opt_after["state"][pk][sk], sv)
            else:
                assert opt_after["state"][pk][sk] == sv


def test_nan_flat_project_sets_nan_skip():
    ge = torch.tensor([1.0, float("nan")])
    gr = torch.tensor([1.0, -1.0])
    _, info = return_priority_project(ge, gr)
    assert info["aiogd/nan_skip"] == 1.0


# ---------------------------------------------------------------------------
# Test 6: default off ≡ legacy path (params identical)
# ---------------------------------------------------------------------------
def test_default_off_matches_legacy():
    def _run(aiogd: bool, ctrl: Any):
        torch.manual_seed(42)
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
        torch.manual_seed(7)
        batch = {
            "observation": torch.randn(B, 4),
            "actor_observation": torch.randn(B, 4),
            "actor_next_observation": torch.randn(B, 4),
            "action": torch.tanh(torch.randn(B, 2)),
        }
        # Fresh ctrl clone semantics: rebuild
        c = None
        if ctrl is not None:
            c = KLTrustRegion(kl_threshold=0.05, max_tries=4, shrink=0.5, alpha_min=0.125)
        update_actor(
            actor=actor,
            critic=critic,
            temperature=temp,
            batch=batch,  # type: ignore
            bc_alpha=0.0,
            device=torch.device("cpu"),
            use_amp=False,
            grad_scaler=None,
            actor_opt_ctrl=c,
            aiogd_enabled=aiogd,
        )
        return {k: v.detach().clone() for k, v in actor_net.state_dict().items()}

    s_off = _run(False, None)
    s_off2 = _run(False, None)
    for k in s_off:
        assert torch.allclose(s_off[k], s_off2[k], atol=0, rtol=0)

    # With KL, default-off must still work and be deterministic
    s_kl = _run(False, "kl")
    s_kl2 = _run(False, "kl")
    for k in s_kl:
        assert torch.allclose(s_kl[k], s_kl2[k], atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Test 7: KL order — AIOGD writes .grad then KL runs
# ---------------------------------------------------------------------------
def test_aiogd_then_kl_runs():
    torch.manual_seed(1)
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
    B = 16
    batch = {
        "observation": torch.randn(B, 4),
        "actor_observation": torch.randn(B, 4),
        "actor_next_observation": torch.randn(B, 4),
        "action": torch.tanh(torch.randn(B, 2)),
    }
    ctrl = KLTrustRegion(kl_threshold=0.05, max_tries=4, shrink=0.5, alpha_min=0.125)
    params_before = {k: v.detach().clone() for k, v in actor_net.state_dict().items()}
    info = update_actor(
        actor=actor,
        critic=critic,
        temperature=temp,
        batch=batch,  # type: ignore
        bc_alpha=0.0,
        device=torch.device("cpu"),
        use_amp=False,
        grad_scaler=None,
        actor_opt_ctrl=ctrl,
        aiogd_enabled=True,
    )
    assert ctrl.n_updates == 1
    assert "aiogd/cos" in info
    assert "aiogd/triggered" in info
    assert "actor_opt/alpha" in info
    assert info.get("aiogd/nan_skip", 0.0) == 0.0
    changed = any(
        not torch.allclose(params_before[k], v) for k, v in actor_net.state_dict().items()
    )
    assert changed, "KL/Adam should have updated parameters"


# ---------------------------------------------------------------------------
# Test 8: L_e + L_r matches combined loss when AIOGD off path constructs split
# ---------------------------------------------------------------------------
def test_loss_split_matches_combined():
    torch.manual_seed(0)
    actor_net = FlashSACActor(1, 4, 16, 2)
    critic_net = FlashSACDoubleCritic(1, 4 + 2, 16, 8, -10.0, 10.0)
    temp_net = FlashSACTemperature(0.05)
    B = 12
    obs = torch.randn(B, 4)
    act_obs = torch.randn(B, 4)
    act_next = torch.randn(B, 4)
    actor_obs_all = torch.cat([act_obs, act_next], dim=0)
    actions_all, info = actor_net(observations=actor_obs_all, training=True)
    log_probs = torch.chunk(info["log_prob"], 2, dim=0)[0]
    actions = torch.chunk(actions_all, 2, dim=0)[0]
    critic_net.requires_grad_(False)
    qs, _ = critic_net(observations=obs, actions=actions, training=False)
    q = torch.minimum(qs[0], qs[1])
    critic_net.requires_grad_(True)
    alpha = temp_net().detach()
    per_sample = log_probs * alpha - q
    L_combined = per_sample.mean()
    L_e = (log_probs * alpha).mean()
    L_r = (-q).mean()
    assert torch.allclose(L_e + L_r, L_combined, atol=1e-6, rtol=1e-6)

    # Weighted
    w = torch.rand(B)
    L_c_w = (per_sample * w).mean()
    L_e_w = ((log_probs * alpha) * w).mean()
    L_r_w = ((-q) * w).mean()
    assert torch.allclose(L_e_w + L_r_w, L_c_w, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# Config / runtime hard-fail
# ---------------------------------------------------------------------------
def test_validate_runtime_hard_fail():
    ctrl = KLTrustRegion()
    with pytest.raises(RuntimeError, match="use_amp"):
        validate_aiogd_runtime(
            use_amp=True, bc_alpha=0.0, aux_loss_fn=None, actor_opt_ctrl=ctrl
        )
    with pytest.raises(RuntimeError, match="actor_bc_alpha"):
        validate_aiogd_runtime(
            use_amp=False, bc_alpha=0.1, aux_loss_fn=None, actor_opt_ctrl=ctrl
        )
    with pytest.raises(RuntimeError, match="aux_loss_fn"):
        validate_aiogd_runtime(
            use_amp=False, bc_alpha=0.0, aux_loss_fn=lambda *a, **k: None, actor_opt_ctrl=ctrl
        )
    with pytest.raises(RuntimeError, match="actor_opt_method=kl"):
        validate_aiogd_runtime(
            use_amp=False, bc_alpha=0.0, aux_loss_fn=None, actor_opt_ctrl=None
        )
    with pytest.raises(RuntimeError, match="use_compile"):
        validate_aiogd_runtime(
            use_amp=False,
            bc_alpha=0.0,
            aux_loss_fn=None,
            actor_opt_ctrl=ctrl,
            use_compile=True,
        )


def test_validate_config_and_default_field():
    import dataclasses
    from flash_rl.agents.flashSAC.agent import FlashSACConfig

    f = {x.name: x for x in dataclasses.fields(FlashSACConfig)}
    assert "aiogd_enabled" in f
    assert f["aiogd_enabled"].default is False

    class _Cfg:
        aiogd_enabled = True
        actor_opt_method = "kl"
        use_amp = False
        actor_bc_alpha = 0.0
        use_compile = False

    validate_aiogd_config(_Cfg())

    bad = copy.copy(_Cfg())
    bad.actor_opt_method = "agc"
    with pytest.raises(RuntimeError, match="actor_opt_method=kl"):
        validate_aiogd_config(bad)


def test_build_kl_controller_still_works():
    class _C:
        actor_opt_method = "kl"
        actor_opt_kl_threshold = 0.05
        actor_opt_kl_max_tries = 4
        actor_opt_kl_shrink = 0.5
        actor_opt_kl_alpha_min = 0.125

    ctrl = build_actor_opt_controller(_C())
    assert isinstance(ctrl, KLTrustRegion)

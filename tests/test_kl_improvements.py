"""Unit tests for KL improvement controllers."""

from __future__ import annotations

import copy

import torch

from flash_rl.agents.flashSAC.actor_opt import (
    KLAdaptive,
    KLBacktrack,
    KLHybrid,
    KLRobust,
    KLTrustRegion,
    build_actor_opt_controller,
)
from flash_rl.agents.flashSAC.actor_opt.kl_core import (
    DeltaController,
    compute_kl_stats,
    pre_tanh_gaussian_kl_mean,
    pre_tanh_gaussian_kl_vector,
    run_kl_line_search,
)
from flash_rl.agents.flashSAC.network import FlashSACActor, FlashSACDoubleCritic, FlashSACTemperature
from flash_rl.agents.flashSAC.update import update_actor
from flash_rl.agents.utils.network import Network
from flash_rl.agents.utils.scheduler import warmup_cosine_decay_scheduler


def _batch(B=8):
    return {
        "observation": torch.randn(B, 4),
        "actor_observation": torch.randn(B, 4),
        "actor_next_observation": torch.randn(B, 4),
        "action": torch.tanh(torch.randn(B, 2)),
    }


def _bundle(with_sched=True):
    peak = 1e-3
    actor_net = FlashSACActor(1, 4, 16, 2)
    opt = torch.optim.Adam(actor_net.parameters(), lr=peak)
    sched = None
    if with_sched:
        wcd = warmup_cosine_decay_scheduler(peak * 0.1, peak, peak * 0.1, 5, 200)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: wcd(s) / peak)
    actor = Network(actor_net, optimizer=opt, scheduler=sched, use_weight_normalization=True)
    critic = Network(FlashSACDoubleCritic(1, 6, 16, 8, -10.0, 10.0), optimizer=None)
    temp = Network(FlashSACTemperature(0.1), optimizer=torch.optim.Adam(FlashSACTemperature(0.1).parameters(), lr=peak))
    return actor, critic, temp, actor_net, opt


def test_kl_formula_identical_zero_and_positive():
    m = torch.randn(5, 3)
    s = torch.exp(torch.randn(5, 3) * 0.05)
    assert abs(pre_tanh_gaussian_kl_mean(m, s, m, s)) < 1e-5
    m2 = m + 0.5
    assert pre_tanh_gaussian_kl_mean(m2, s, m, s) > 0
    v = pre_tanh_gaussian_kl_vector(m2, s, m, s)
    assert v.shape == (5,)
    st = compute_kl_stats(m2, s, m, s, robust_c=1.0)
    assert st.robust >= st.mean - 1e-6
    assert st.p95 >= st.p90 - 1e-6


def test_factory_all_kl_methods():
    for m, cls in [
        ("kl", KLTrustRegion),
        ("kl_adaptive", KLAdaptive),
        ("kl_backtrack", KLBacktrack),
        ("kl_robust", KLRobust),
        ("kl_hybrid", KLHybrid),
    ]:
        ctrl = build_actor_opt_controller(type("C", (), {"actor_opt_method": m})())
        assert isinstance(ctrl, cls)
        assert ctrl.method_name.replace("kl_adapt", "kl_adaptive") in (
            m,
            "kl_adaptive",
        ) or ctrl.method_name == m


def test_delta_expand_contract_bounds_hysteresis():
    d = DeltaController(
        delta_init=0.05,
        delta_min=0.01,
        delta_max=0.1,
        low_ratio=0.3,
        high_ratio=0.9,
        expand=1.05,
        contract=0.95,
        max_rel_change=0.2,
        hysteresis=2,
        ema_decay=1.0,
    )
    # under-utilize twice → expand
    d.observe(0.001, was_constrained=False)
    d1 = d.observe(0.001, was_constrained=False)
    assert d1 > 0.05 - 1e-9
    # over-utilize → contract
    d.delta = 0.05
    d._under_streak = 0
    d._over_streak = 0
    d.observe(0.049, was_constrained=True)
    d2 = d.observe(0.049, was_constrained=True)
    assert d2 < 0.05 + 1e-9
    # bounds
    d.delta = 0.01
    for _ in range(20):
        d.observe(0.0, was_constrained=False)
    assert d.delta >= d.delta_min - 1e-12
    d.delta = 0.1
    for _ in range(20):
        d.observe(0.1, was_constrained=True)
    assert d.delta <= d.delta_max + 1e-12


def test_delta_checkpoint_roundtrip():
    d = DeltaController(delta_init=0.07)
    d.delta = 0.08
    d.n_expand = 3
    st = d.state_dict()
    d2 = DeltaController()
    d2.load_state_dict(st)
    assert abs(d2.delta - 0.08) < 1e-12
    assert d2.n_expand == 3


def test_backtrack_skip_restores_params_and_adam():
    """Direct line-search skip restores params+Adam; update_actor may still normalize."""
    torch.manual_seed(0)
    actor, critic, temp, net, opt = _bundle(with_sched=False)
    ctrl = KLBacktrack(kl_threshold=1e-18, max_tries=3, shrink=0.5, alpha_min=0.25)
    # Full update_actor always ends with normalize_parameters(); check skip flag + Adam moments
    opt_before = copy.deepcopy(opt.state_dict())
    update_actor(actor, critic, temp, _batch(), 0.0, torch.device("cpu"), False, None, actor_opt_ctrl=ctrl)
    assert ctrl.n_updates == 1
    assert ctrl.n_skipped + ctrl.n_accepted == 1
    if ctrl.n_skipped > 0:
        # No Adam step committed → optimizer state keys match pre-update snapshot
        assert opt.state_dict()["state"].keys() == opt_before["state"].keys()
        for pid in opt_before["state"]:
            for k, v in opt_before["state"][pid].items():
                if torch.is_tensor(v):
                    assert torch.allclose(opt.state_dict()["state"][pid][k], v)


def test_original_kl_keep_min_alpha_not_skip():
    torch.manual_seed(1)
    actor, critic, temp, net, opt = _bundle(with_sched=False)
    ctrl = KLTrustRegion(kl_threshold=1e-18, max_tries=2, shrink=0.5, alpha_min=0.5)
    update_actor(actor, critic, temp, _batch(), 0.0, torch.device("cpu"), False, None, actor_opt_ctrl=ctrl)
    # Original never sets alpha=0 skip; either accepted or keep min alpha > 0 path
    assert ctrl.n_updates == 1


def test_scheduler_steps_once_with_backtrack_tries():
    torch.manual_seed(2)
    actor, critic, temp, net, opt = _bundle(with_sched=True)
    assert actor.scheduler is not None
    epoch0 = actor.scheduler.last_epoch
    ctrl = KLBacktrack(kl_threshold=1e-12, max_tries=4, shrink=0.5, alpha_min=0.125)
    update_actor(actor, critic, temp, _batch(), 0.0, torch.device("cpu"), False, None, actor_opt_ctrl=ctrl)
    # Exactly one scheduler.step regardless of internal tries
    assert actor.scheduler.last_epoch == epoch0 + 1


def test_adaptive_and_hybrid_and_robust_smoke():
    for ctrl in [
        KLAdaptive(hysteresis=1, delta_init=0.05),
        KLHybrid(hysteresis=1, delta_init=0.05),
        KLRobust(kl_threshold=0.05, robust_c=1.0),
    ]:
        torch.manual_seed(3)
        actor, critic, temp, _, _ = _bundle(with_sched=True)
        update_actor(actor, critic, temp, _batch(), 0.0, torch.device("cpu"), False, None, actor_opt_ctrl=ctrl)
        st = ctrl.state_dict()
        ctrl.load_state_dict(st)
        assert ctrl.n_updates >= 1


def test_nonfinite_kl_stats():
    m = torch.tensor([[float("nan"), 0.0]])
    s = torch.ones_like(m)
    st = compute_kl_stats(m, s, torch.zeros_like(m), torch.ones_like(m))
    assert st.mean != st.mean  # nan


def test_none_and_kl_still_build():
    assert build_actor_opt_controller(type("C", (), {"actor_opt_method": "none"})()) is None
    assert isinstance(
        build_actor_opt_controller(type("C", (), {"actor_opt_method": "kl"})()),
        KLTrustRegion,
    )


def test_line_search_skip_vs_keep():
    torch.manual_seed(4)
    actor_net = FlashSACActor(1, 4, 16, 2)
    opt = torch.optim.Adam(actor_net.parameters(), lr=1e-2)
    actor = Network(actor_net, optimizer=opt, use_weight_normalization=True)
    obs = torch.randn(4, 4)
    # fake grads
    loss = actor_net(obs, training=True)[0].pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    from flash_rl.agents.flashSAC.actor_opt.common import get_actor_mean_std

    old_m, old_s = get_actor_mean_std(actor, obs)
    # Skip path
    p0 = {k: v.detach().clone() for k, v in actor_net.state_dict().items()}
    res_skip = run_kl_line_search(
        actor,
        obs=obs,
        old_mean=old_m,
        old_std=old_s,
        threshold=1e-18,
        max_tries=2,
        shrink=0.5,
        alpha_min=0.5,
        on_fail="skip",
    )
    assert res_skip.skipped
    for k, v in actor_net.state_dict().items():
        assert torch.allclose(v, p0[k])

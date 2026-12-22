"""Unit tests for Critic budget scheduling (E0–E3)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from flash_rl.agents.flashSAC.critic_budget.base import build_critic_budget_controller
from flash_rl.agents.flashSAC.critic_budget.common import distributional_residuals
from flash_rl.agents.flashSAC.critic_budget.e0_fixed import FixedUTD075
from flash_rl.agents.flashSAC.critic_budget.e1_dbr_etcu import DBRETCU
from flash_rl.agents.flashSAC.critic_budget.e2_dccg import DCCG
from flash_rl.agents.flashSAC.critic_budget.e3_abac import ABAC


def test_factory_none():
    assert build_critic_budget_controller(SimpleNamespace(critic_budget_method="none")) is None


def test_e0_utd_and_actor_due():
    ctrl = FixedUTD075()
    steps = []
    actor_dues = []
    for s in range(400):
        due = s % 2 == 0
        n, st = ctrl.plan(do_actor_update=due, update_step=s)
        ctrl.on_ema()
        steps.append(n)
        actor_dues.append(due)
        if due:
            assert n >= 1
    utd = sum(steps) / len(steps)
    assert abs(utd - 0.75) < 1e-9
    assert abs(st["critic_budget/actual_UTD"] - utd) < 1e-12
    assert ctrl.tracker.ema_calls == 400
    # Pattern: skip only on step%4==1
    for s, n in enumerate(steps):
        if s % 4 == 1:
            assert n == 0
        else:
            assert n == 1


def test_e1_warmup_always_updates():
    ctrl = DBRETCU(warmup_updates=5, plateau_patience=3)
    for s in range(5):
        n, _ = ctrl.plan(do_actor_update=(s % 2 == 0), update_step=s)
        assert n == 1
        ctrl.observe({"critic/D_mean": 1.0, "critic/D_tail": 1.2})
        ctrl.on_ema()


def test_e1_high_d_mean_updates():
    ctrl = DBRETCU(warmup_updates=4, plateau_patience=3)
    for s in range(4):
        ctrl.plan(do_actor_update=False, update_step=s)
        ctrl.observe({"critic/D_mean": 1.0 + 0.1 * s, "critic/D_tail": 1.0})
        ctrl.on_ema()
    assert ctrl.residual.calibrated
    ctrl.residual.last_d_mean = ctrl.residual.thr_d_mean_high + 1.0
    ctrl.residual.last_d_tail = 0.0
    n, st = ctrl.plan(do_actor_update=False, update_step=10)
    assert n == 1
    assert st["critic_budget/trigger_reason"] in (12.0, 11.0, 14.0, 1.0)


def test_e1_high_d_tail_updates():
    ctrl = DBRETCU(warmup_updates=4, plateau_patience=3)
    for s in range(4):
        ctrl.plan(do_actor_update=False, update_step=s)
        ctrl.observe({"critic/D_mean": 0.5, "critic/D_tail": 1.0 + 0.1 * s})
        ctrl.on_ema()
    ctrl.residual.last_d_mean = 0.0
    ctrl.residual.last_d_tail = ctrl.residual.thr_d_tail_high + 1.0
    n, _ = ctrl.plan(do_actor_update=False, update_step=20)
    assert n == 1


def test_e1_low_plateau_can_skip():
    ctrl = DBRETCU(warmup_updates=4, plateau_patience=3, max_consecutive_skips=1)
    # Warmup with flat low residuals
    for s in range(4):
        ctrl.plan(do_actor_update=False, update_step=s)
        ctrl.observe({"critic/D_mean": 0.1, "critic/D_tail": 0.1})
        ctrl.on_ema()
    # Force calibration thresholds so current is low
    ctrl.residual.thr_d_mean_low = 0.2
    ctrl.residual.thr_d_mean_high = 0.8
    ctrl.residual.thr_d_tail_low = 0.2
    ctrl.residual.thr_d_tail_high = 0.8
    ctrl.residual.calibrated = True
    ctrl.residual.plateau_count = 5
    ctrl.residual.last_d_mean = 0.05
    ctrl.residual.last_d_tail = 0.05
    # Push UTD well ahead so skip allowed (projected critic/env >= target).
    ctrl.tracker.critic_steps = 300
    ctrl.tracker.env_calls = 100
    ctrl.tracker.consecutive_skips = 0
    n, st = ctrl.plan(do_actor_update=False, update_step=100)
    assert n == 0, st
    assert st["critic_budget/trigger_reason"] == 20.0


def test_e1_actor_due_never_skips():
    ctrl = DBRETCU(warmup_updates=0)
    ctrl.residual.calibrated = True
    ctrl.residual.completed_updates = 100
    ctrl.residual.plateau_count = 10
    ctrl.residual.thr_d_mean_low = 1.0
    ctrl.residual.thr_d_tail_low = 1.0
    ctrl.residual.thr_d_mean_high = 2.0
    ctrl.residual.thr_d_tail_high = 2.0
    ctrl.residual.last_d_mean = 0.1
    ctrl.residual.last_d_tail = 0.1
    ctrl.tracker.critic_steps = 1000
    ctrl.tracker.env_calls = 1000
    n, _ = ctrl.plan(do_actor_update=True, update_step=0)
    assert n >= 1


def test_e2_high_js_must_update():
    ctrl = DCCG(warmup_updates=4)
    for s in range(4):
        ctrl.plan(do_actor_update=False, update_step=s)
        ctrl.observe(
            {
                "critic/D_mean": 0.1,
                "critic/D_tail": 0.1,
                "critic/JS_mean": 0.01,
                "critic/JS_tail": 0.02,
            }
        )
        ctrl.on_ema()
    ctrl.residual.thr_d_mean_low = 0.2
    ctrl.residual.thr_d_tail_low = 0.2
    ctrl.residual.thr_d_mean_high = 0.9
    ctrl.residual.thr_d_tail_high = 0.9
    ctrl.residual.thr_js_mean_low = 0.05
    ctrl.residual.thr_js_tail_high = 0.1
    ctrl.residual.calibrated = True
    ctrl.residual.plateau_count = 10
    ctrl.residual.last_d_mean = 0.05
    ctrl.residual.last_d_tail = 0.05
    ctrl.residual.last_js_mean = 0.5  # high JS
    ctrl.residual.last_js_tail = 0.6
    ctrl.tracker.critic_steps = 200
    ctrl.tracker.env_calls = 100
    n, st = ctrl.plan(do_actor_update=False, update_step=50)
    assert n == 1
    assert st["critic_budget/trigger_reason"] == 16.0


def test_e2_low_js_alone_cannot_skip():
    ctrl = DCCG(warmup_updates=4)
    for s in range(4):
        ctrl.plan(do_actor_update=False, update_step=s)
        ctrl.observe(
            {
                "critic/D_mean": 1.0,
                "critic/D_tail": 1.0,
                "critic/JS_mean": 0.01,
                "critic/JS_tail": 0.02,
            }
        )
        ctrl.on_ema()
    # Low JS but high residual → must update (not skip)
    ctrl.residual.thr_js_mean_low = 0.05
    ctrl.residual.thr_js_tail_high = 0.1
    ctrl.residual.thr_d_mean_low = 0.1
    ctrl.residual.thr_d_tail_low = 0.1
    ctrl.residual.thr_d_mean_high = 0.5
    ctrl.residual.thr_d_tail_high = 0.5
    ctrl.residual.calibrated = True
    ctrl.residual.last_js_mean = 0.01
    ctrl.residual.last_js_tail = 0.02
    ctrl.residual.last_d_mean = 0.8  # high
    ctrl.residual.last_d_tail = 0.8
    ctrl.residual.plateau_count = 0
    n, _ = ctrl.plan(do_actor_update=False, update_step=10)
    assert n == 1


def test_e3_high_error_double_with_budget():
    ctrl = ABAC(warmup_updates=4, token_income=0.75, token_max=2.0)
    for s in range(4):
        ctrl.plan(do_actor_update=False, update_step=s)
        ctrl.observe({"critic/D_mean": 0.5, "critic/D_tail": 0.5})
        ctrl.on_ema()
    ctrl.residual.calibrated = True
    ctrl.residual.thr_d_mean_high = 0.2
    ctrl.residual.thr_d_tail_high = 0.2
    ctrl.residual.thr_d_mean_low = 0.05
    ctrl.residual.thr_d_tail_low = 0.05
    ctrl.residual.last_d_mean = 1.0
    ctrl.residual.last_d_tail = 1.0
    # Accumulate tokens
    ctrl.tokens = 2.0
    n, st = ctrl.plan(do_actor_update=False, update_step=10)
    assert n == 2
    assert st["critic_budget/planned_steps"] == 2.0


def test_e3_low_plateau_skip():
    ctrl = ABAC(warmup_updates=4)
    for s in range(4):
        ctrl.plan(do_actor_update=False, update_step=s)
        ctrl.observe({"critic/D_mean": 0.1, "critic/D_tail": 0.1})
        ctrl.on_ema()
    ctrl.residual.calibrated = True
    ctrl.residual.thr_d_mean_low = 0.2
    ctrl.residual.thr_d_tail_low = 0.2
    ctrl.residual.thr_d_mean_high = 0.8
    ctrl.residual.thr_d_tail_high = 0.8
    ctrl.residual.last_d_mean = 0.05
    ctrl.residual.last_d_tail = 0.05
    ctrl.residual.plateau_count = 5
    ctrl.tracker.critic_steps = 200
    ctrl.tracker.env_calls = 100
    ctrl.tokens = 2.0
    n, st = ctrl.plan(do_actor_update=False, update_step=50)
    assert n == 0


def test_e3_token_cap_and_max_two():
    ctrl = ABAC(warmup_updates=0)
    ctrl.residual.calibrated = True
    ctrl.residual.completed_updates = 100
    ctrl.tokens = 0.0
    for _ in range(10):
        ctrl.plan(do_actor_update=False, update_step=0)
        assert ctrl.tokens <= 2.0 + 1e-9
    ctrl.residual.high_error = lambda: True  # type: ignore
    ctrl.residual.rising_error = lambda: False  # type: ignore
    ctrl.tokens = 2.0
    n, _ = ctrl.plan(do_actor_update=False, update_step=1)
    assert n <= 2


def test_residuals_nonneg():
    B, bins = 32, 11
    p = torch.softmax(torch.randn(B, bins), dim=-1)
    log_q = torch.log_softmax(torch.randn(2, B, bins), dim=-1)
    r = distributional_residuals(target_probs=p, pred_log_probs=log_q)
    assert float(r["D_mean"]) >= 0
    assert float(r["JS_mean"]) >= 0


def test_e0_deterministic():
    a = FixedUTD075()
    b = FixedUTD075()
    sa, sb = [], []
    for s in range(64):
        na, _ = a.plan(do_actor_update=s % 2 == 0, update_step=s)
        nb, _ = b.plan(do_actor_update=s % 2 == 0, update_step=s)
        sa.append(na)
        sb.append(nb)
    assert sa == sb

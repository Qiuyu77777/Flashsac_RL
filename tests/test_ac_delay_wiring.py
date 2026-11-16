"""Wiring tests for A+C-v2 delayed age-decay β (CPU-only, no RL training).

Coverage:
  * train.py update fragment: set_schedule_env_step(env_step) before agent.update()
  * FlashSACAgent.set_schedule_env_step → ScheduledSampler._env_step
  * Config fields → ScheduleConfig → effective β / A still on / C master off

Does NOT execute the full train.py loop, env, or networks. If train.py diverges
from the mirrored fragment or AST check, these tests should fail or be updated.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flash_rl.agents.flashSAC.agent import FlashSACAgent, FlashSACConfig
from flash_rl.buffers.sample_schedule import ScheduleConfig, ScheduledSampler
from flash_rl.buffers.torch_buffer import TorchUniformBuffer
import gymnasium as gym


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = ROOT / "train.py"


def _make_buffer(max_length: int = 100, min_length: int = 10, batch_size: int = 8):
    obs = gym.spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32)
    act = gym.spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
    return TorchUniformBuffer(
        observation_space=obs,
        action_space=act,
        n_step=1,
        gamma=0.99,
        max_length=max_length,
        min_length=min_length,
        sample_batch_size=batch_size,
        device_type="cpu",
    )


def _fill(buf: TorchUniformBuffer, n: int) -> None:
    for i in range(n):
        obs = np.full((1, 4), float(i), dtype=np.float32)
        act = np.zeros((1, 2), dtype=np.float32)
        rew = np.array([1.0], dtype=np.float32)
        z = np.array([0.0], dtype=np.float32)
        nxt = np.full((1, 4), float(i + 1), dtype=np.float32)
        buf.add(
            {
                "observation": obs,
                "action": act,
                "reward": rew,
                "terminated": z,
                "truncated": z,
                "next_observation": nxt,
            }
        )


def _schedule_cfg_from_agent_fields(cfg: SimpleNamespace) -> ScheduleConfig:
    """Mirror FlashSACAgent.__init__ ScheduleConfig construction (keep in sync)."""
    return ScheduleConfig(
        enable_fresh_stale_mixing=cfg.enable_fresh_stale_mixing,
        fresh_data_ratio=cfg.fresh_data_ratio,
        stale_data_ratio=cfg.stale_data_ratio,
        fresh_data_window=cfg.fresh_data_window,
        stale_data_max_age=cfg.stale_data_max_age,
        partition_fallback=cfg.partition_fallback,
        enable_age_weighted_sampling=cfg.enable_age_weighted_sampling,
        age_decay_mode=cfg.age_decay_mode,
        age_scale=cfg.age_scale,
        age_decay_beta=cfg.age_decay_beta,
        age_decay_alpha=cfg.age_decay_alpha,
        age_linear_q_min=cfg.age_linear_q_min,
        uniform_mix=cfg.uniform_mix,
        min_sampling_weight=cfg.min_sampling_weight,
        max_sampling_weight=cfg.max_sampling_weight,
        age_decay_enable_after_env_steps=cfg.age_decay_enable_after_env_steps,
        age_decay_warmup_env_steps=cfg.age_decay_warmup_env_steps,
    )


def _train_py_update_fragment(agent, env_step: int, updates: float = 1.0):
    """Minimal copy of train.py's update wiring (lines ~155–163).

    Limitation: does not run the outer interaction loop, env.step, or logging.
    """
    update_counter = float(updates)
    update_info = {}
    while update_counter >= 1:
        if hasattr(agent, "set_schedule_env_step"):
            agent.set_schedule_env_step(env_step)
        update_info = agent.update()
        update_counter -= 1
    return update_info


class _WiringSpyAgent:
    """Stand-in for FlashSACAgent: real set_schedule_env_step + sample-only update."""

    def __init__(self, sampler: ScheduledSampler):
        self._scheduled_sampler = sampler
        self.call_order: list[tuple[str, int | None]] = []

    def set_schedule_env_step(self, env_step: int) -> None:
        # Bind the real FlashSACAgent method body semantics.
        FlashSACAgent.set_schedule_env_step(self, env_step)
        self.call_order.append(("set_schedule_env_step", int(env_step)))

    def update(self) -> dict[str, float]:
        # Mirror agent.update()'s sampling prefix only (no networks / GPU).
        assert self._scheduled_sampler.enabled
        env_at_sample = int(self._scheduled_sampler._env_step)
        self.call_order.append(("update_sample", env_at_sample))
        self._scheduled_sampler.sample()
        info = self._scheduled_sampler.get_stats()
        self.call_order.append(("stats_logged", int(info["schedule/env_step"])))
        return info


def test_train_py_ast_set_env_step_before_update():
    """Static check: train.py while-update body calls set_schedule_env_step before update."""
    tree = ast.parse(TRAIN_PY.read_text(encoding="utf-8"))
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.While):
            continue
        names: list[str] = []
        for stmt in node.body:
            for call in ast.walk(stmt):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                if isinstance(func, ast.Attribute):
                    names.append(func.attr)
        if "set_schedule_env_step" in names and "update" in names:
            assert names.index("set_schedule_env_step") < names.index("update"), names
            found = True
            break
    assert found, "train.py while-loop with set_schedule_env_step + update not found"


def test_train_fragment_sets_env_step_before_each_update_sample():
    buf = _make_buffer(max_length=80, min_length=10, batch_size=8)
    _fill(buf, 50)
    sampler = ScheduledSampler(
        buf,
        ScheduleConfig(
            enable_fresh_stale_mixing=True,
            fresh_data_ratio=0.3,
            fresh_data_window=20,
            enable_age_weighted_sampling=True,
            age_decay_beta=0.2,
            age_scale=100.0,
            uniform_mix=0.1,
            age_decay_enable_after_env_steps=100_000,
            age_decay_warmup_env_steps=0,
        ),
        torch.device("cpu"),
    )
    sampler.notify_writes(0, 50)
    agent = _WiringSpyAgent(sampler)

    info = _train_py_update_fragment(agent, env_step=99_999, updates=1.0)
    assert agent.call_order[0] == ("set_schedule_env_step", 99_999)
    assert agent.call_order[1] == ("update_sample", 99_999)
    assert info["schedule/age_beta"] == 0.0
    assert info["schedule/env_step"] == 99_999.0

    agent.call_order.clear()
    info = _train_py_update_fragment(agent, env_step=100_000, updates=2.0)
    # Two updates, each must set then sample with the same env_step.
    assert agent.call_order == [
        ("set_schedule_env_step", 100_000),
        ("update_sample", 100_000),
        ("stats_logged", 100_000),
        ("set_schedule_env_step", 100_000),
        ("update_sample", 100_000),
        ("stats_logged", 100_000),
    ]
    assert info["schedule/age_beta"] == pytest.approx(0.2)
    assert info["schedule/age_beta_target"] == pytest.approx(0.2)


def test_flashsac_agent_set_schedule_env_step_propagates_to_sampler():
    buf = _make_buffer(max_length=40, min_length=5, batch_size=4)
    _fill(buf, 30)
    sampler = ScheduledSampler(
        buf,
        ScheduleConfig(
            enable_fresh_stale_mixing=True,
            enable_age_weighted_sampling=True,
            age_decay_beta=0.2,
            age_decay_enable_after_env_steps=100_000,
        ),
        torch.device("cpu"),
    )
    agent = SimpleNamespace(_scheduled_sampler=sampler)
    FlashSACAgent.set_schedule_env_step(agent, 99_999)
    assert sampler._env_step == 99_999
    assert sampler.effective_beta() == 0.0
    FlashSACAgent.set_schedule_env_step(agent, 100_000)
    assert sampler._env_step == 100_000
    assert sampler.effective_beta() == pytest.approx(0.2)


def test_config_path_delay_thresholds_and_a_still_on():
    """FlashSACConfig delay fields → ScheduleConfig → β schedule; A still mixes."""
    # Defaults on dataclass (YAML not required); override only delay + keep A+C on.
    cfg = SimpleNamespace(
        enable_fresh_stale_mixing=True,
        fresh_data_ratio=0.3,
        stale_data_ratio=None,
        fresh_data_window=20,
        stale_data_max_age=None,
        partition_fallback="fill_from_other",
        enable_age_weighted_sampling=True,
        age_decay_mode="exponential",
        age_scale=100.0,
        age_decay_beta=0.2,
        age_decay_alpha=1.0,
        age_linear_q_min=0.05,
        uniform_mix=0.1,
        min_sampling_weight=None,
        max_sampling_weight=None,
        age_decay_enable_after_env_steps=100_000,
        age_decay_warmup_env_steps=0,
    )
    # Confirm FlashSACConfig exposes the same field names/defaults for Hydra.
    assert FlashSACConfig.__dataclass_fields__["age_decay_enable_after_env_steps"].default == 0
    assert FlashSACConfig.__dataclass_fields__["age_decay_warmup_env_steps"].default == 0

    sched = _schedule_cfg_from_agent_fields(cfg)
    buf = _make_buffer(max_length=60, min_length=8, batch_size=16)
    _fill(buf, 40)
    sampler = ScheduledSampler(buf, sched, torch.device("cpu"))
    sampler.notify_writes(0, 40)
    agent = _WiringSpyAgent(sampler)

    info = _train_py_update_fragment(agent, 99_999)
    assert info["schedule/age_beta"] == 0.0
    assert info["schedule/c_age_enabled"] == 1.0
    assert info["schedule/target_fresh_ratio"] == pytest.approx(0.3)
    assert 0.0 <= info["schedule/fresh_ratio"] <= 1.0

    info = _train_py_update_fragment(agent, 100_000)
    assert info["schedule/age_beta"] == pytest.approx(0.2)
    assert info["schedule/age_beta_target"] == pytest.approx(0.2)


def test_config_path_c_master_off_uses_c_disabled_branch():
    cfg = SimpleNamespace(
        enable_fresh_stale_mixing=True,
        fresh_data_ratio=0.3,
        stale_data_ratio=None,
        fresh_data_window=20,
        stale_data_max_age=None,
        partition_fallback="fill_from_other",
        enable_age_weighted_sampling=False,
        age_decay_mode="exponential",
        age_scale=100.0,
        age_decay_beta=0.2,
        age_decay_alpha=1.0,
        age_linear_q_min=0.05,
        uniform_mix=0.1,
        min_sampling_weight=None,
        max_sampling_weight=None,
        age_decay_enable_after_env_steps=100_000,
        age_decay_warmup_env_steps=0,
    )
    sched = _schedule_cfg_from_agent_fields(cfg)
    buf = _make_buffer(max_length=60, min_length=8, batch_size=16)
    _fill(buf, 40)
    sampler = ScheduledSampler(buf, sched, torch.device("cpu"))
    sampler.notify_writes(0, 40)
    agent = _WiringSpyAgent(sampler)

    info = _train_py_update_fragment(agent, 500_000)
    assert info["schedule/c_age_enabled"] == 0.0
    assert info["schedule/age_beta"] == 0.0
    # C-off path: _sample_from_pool uses randint (not multinomial); pool probs uniform.
    fresh = sampler._physical_by_age_range(0, 19)
    p = sampler._pool_probs(fresh)
    assert torch.allclose(p, torch.full_like(p, 1.0 / fresh.numel()), atol=1e-6)

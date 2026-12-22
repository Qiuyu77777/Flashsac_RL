"""CPU checks for historical A+C + KL + calibrated entropy and earlier policy LR decay."""

import math
from types import SimpleNamespace

import hydra
import pytest
from omegaconf import OmegaConf

from flash_rl.agents.flashSAC.actor_opt.base import build_actor_opt_controller
from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion
from flash_rl.agents.flashSAC.early import check, entropy_shift, policy_lr
from flash_rl.agents.flashSAC.precision import CalibratedTemperature
from flash_rl.agents.utils.scheduler import warmup_cosine_decay_scheduler
from run_p_both import ROOT, overrides, verify


def test_historical_results():
    verify()


@pytest.mark.parametrize("seed", range(3))
def test_p_both(seed):
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", lambda x: eval(x, {"__builtins__": {"int": int}}))
    with hydra.initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = hydra.compose(config_name="flashSAC_base", overrides=overrides(seed))
        OmegaConf.resolve(cfg)
    a = SimpleNamespace(**OmegaConf.to_container(cfg.agent, resolve=True))
    check(a)
    assert cfg.seed == a.seed == seed
    assert cfg.num_eval_episodes == 50 and cfg.num_env_steps == 1000000
    assert a.learning_rate_decay_step == 1000000
    assert a.enable_fresh_stale_mixing and a.enable_age_weighted_sampling
    assert a.sample_batch_size == 512 and a.fresh_data_window == 10000
    assert a.age_decay_beta == 0.2 and a.fresh_data_ratio == 0.3
    ctrl = build_actor_opt_controller(a)
    assert type(ctrl) is CalibratedTemperature
    assert type(ctrl).run_optimizer_step is KLTrustRegion.run_optimizer_step
    assert ctrl.kl_threshold == 0.05 and ctrl.max_tries == 4 and ctrl.warmup == 10000
    assert ctrl.shrink == 0.5 and ctrl.alpha_min == 0.125
    assert not a.early_kl_end and not a.early_fixed and not a.enable_direction_alignment
    assert entropy_shift(30000, 0.8, a) == 0
    assert math.isclose(entropy_shift(165000, 0.8, a), 0.4)
    assert entropy_shift(300000, 0.8, a) == 0.8
    original = warmup_cosine_decay_scheduler(0.0003, 0.0003, 0.00015, 1, 1000000)
    assert policy_lr(10000, a, original) == original(10000)
    assert policy_lr(320000, a, original) == a.learning_rate_end == 0.00015

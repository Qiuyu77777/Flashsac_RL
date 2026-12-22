"""Actor optimization controllers (step application only; SAC loss unchanged)."""

from flash_rl.agents.flashSAC.actor_opt.agc import AdaptiveGradientClipping
from flash_rl.agents.flashSAC.actor_opt.ass import AdaptiveStepScaling
from flash_rl.agents.flashSAC.actor_opt.base import ActorOptController, build_actor_opt_controller
from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion
from flash_rl.agents.flashSAC.actor_opt.kl_calibrated import KLCalibrated
from flash_rl.agents.flashSAC.actor_opt.kl_adaptive import KLAdaptive
from flash_rl.agents.flashSAC.actor_opt.kl_backtrack import KLBacktrack
from flash_rl.agents.flashSAC.actor_opt.kl_hybrid import KLHybrid
from flash_rl.agents.flashSAC.actor_opt.kl_optimal import KLOptimal
from flash_rl.agents.flashSAC.actor_opt.kl_robust import KLRobust
from flash_rl.agents.flashSAC.actor_opt.natr import NoiseAwareTrustRegion

__all__ = [
    "ActorOptController",
    "AdaptiveGradientClipping",
    "AdaptiveStepScaling",
    "KLTrustRegion",
    "KLCalibrated",
    "KLAdaptive",
    "KLBacktrack",
    "KLRobust",
    "KLHybrid",
    "KLOptimal",
    "NoiseAwareTrustRegion",
    "build_actor_opt_controller",
]

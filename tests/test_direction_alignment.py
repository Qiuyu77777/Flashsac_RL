"""Direction gate sits after the original KL step and does not change that step's search."""

import math

import torch
from torch import nn

from flash_rl.agents.flashSAC.actor_opt.base import build_actor_opt_controller
from flash_rl.agents.flashSAC.actor_opt.direction_alignment import DirectionAlignmentGate
from flash_rl.agents.flashSAC.actor_opt.kl import KLTrustRegion


def _cfg(**kwargs):
    base = {"actor_opt_method": "kl"}
    base.update(kwargs)
    return type("C", (), base)()


class _Tiny(nn.Module):
    def __init__(self, values: list[float]) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(values, dtype=torch.float32))


class _Actor:
    def __init__(self, values: list[float]) -> None:
        self.network = _Tiny(values)


def test_original_kl_is_unchanged_when_the_gate_is_off():
    ctrl = build_actor_opt_controller(_cfg())
    assert isinstance(ctrl, KLTrustRegion)
    assert ctrl.direction_gate is None
    assert ctrl.kl_threshold == 0.05
    assert ctrl.max_tries == 4
    assert ctrl.shrink == 0.5
    assert ctrl.alpha_min == 0.125


def test_gate_uses_the_written_defaults():
    ctrl = build_actor_opt_controller(
        _cfg(enable_direction_alignment=True)
    )
    gate = ctrl.direction_gate
    assert isinstance(gate, DirectionAlignmentGate)
    assert gate.beta == 0.7
    assert gate.eta_min == 0.5
    assert gate.kappa == 3.0


def test_first_step_is_unscaled_and_an_orthogonal_step_uses_the_sigmoid():
    gate = DirectionAlignmentGate(beta=0.7, eta_min=0.5, kappa=3.0)
    actor = _Actor([0.0, 0.0])
    old = [actor.network.w.detach().clone()]
    with torch.no_grad():
        actor.network.w.copy_(torch.tensor([2.0, 0.0]))
    info = gate.apply(actor, old)
    assert info["actor_opt/eta"] == 1.0
    assert info["actor_opt/cos_phi"] == 0.0
    assert torch.allclose(actor.network.w, torch.tensor([2.0, 0.0]))

    old = [actor.network.w.detach().clone()]
    with torch.no_grad():
        actor.network.w.copy_(torch.tensor([2.0, 4.0]))
    info = gate.apply(actor, old)
    expected = 0.5 + 0.5 * (1.0 / (1.0 + math.exp(0.0)))
    assert abs(info["actor_opt/eta"] - expected) < 1e-6
    assert abs(info["actor_opt/cos_phi"]) < 1e-6
    assert torch.allclose(actor.network.w, torch.tensor([2.0, 0.75 * 4.0]), atol=1e-5)


def test_opposed_direction_is_shrunk_but_not_below_eta_min():
    gate = DirectionAlignmentGate(beta=0.0, eta_min=0.5, kappa=3.0)
    actor = _Actor([0.0])
    old = [actor.network.w.detach().clone()]
    with torch.no_grad():
        actor.network.w.copy_(torch.tensor([1.0]))
    gate.apply(actor, old)

    old = [actor.network.w.detach().clone()]
    with torch.no_grad():
        actor.network.w.copy_(torch.tensor([0.0]))
    info = gate.apply(actor, old)
    cos = -1.0
    sigmoid = 1.0 / (1.0 + math.exp(-3.0 * cos))
    eta = 0.5 + 0.5 * sigmoid
    assert abs(info["actor_opt/cos_phi"] - cos) < 1e-5
    assert abs(info["actor_opt/eta"] - eta) < 1e-5
    assert eta > 0.5
    # Step was -1. Applied step is eta * -1, so the weight lands at 1 + eta * (0 - 1).
    assert torch.allclose(actor.network.w, torch.tensor([1.0 - eta]), atol=1e-5)

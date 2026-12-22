"""Update-direction cosine gate applied after the KL line search.

Does not change the KL budget, the Adam moments, or the Actor loss.
The accepted KL step Δθ_step is rescaled to η Δθ_step on the parameters only.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from flash_rl.agents.flashSAC.actor_opt.common import actor_trainable_params
from flash_rl.agents.utils.network import Network


class DirectionAlignmentGate:
    def __init__(
        self,
        *,
        beta: float = 0.7,
        eta_min: float = 0.5,
        kappa: float = 3.0,
        eps: float = 1e-12,
    ) -> None:
        self.beta = float(beta)
        self.eta_min = float(eta_min)
        self.kappa = float(kappa)
        self.eps = float(eps)
        self._m: torch.Tensor | None = None

    @torch.no_grad()
    def apply(self, actor: Network, old_params: list[torch.Tensor]) -> dict[str, float]:
        params = actor_trainable_params(actor)
        if len(params) != len(old_params):
            raise RuntimeError("direction gate parameter snapshot does not match the actor")

        g = torch.cat([(p.data - old).reshape(-1) for p, old in zip(params, old_params)])
        g_norm = torch.linalg.vector_norm(g)
        if self._m is None or self._m.numel() != g.numel():
            self._m = torch.zeros_like(g)
        m = self._m.to(device=g.device, dtype=g.dtype)
        m_norm = torch.linalg.vector_norm(m)

        if float(m_norm) <= self.eps or float(g_norm) <= self.eps:
            eta = 1.0
            cos = 0.0
        else:
            cos_t = torch.dot(g, m) / (g_norm * m_norm + self.eps)
            cos = float(cos_t.item())
            sigmoid = 1.0 / (1.0 + math.exp(-self.kappa * cos))
            eta = self.eta_min + (1.0 - self.eta_min) * sigmoid

        if float(g_norm) > self.eps and eta != 1.0:
            for p, old in zip(params, old_params):
                p.data.copy_(old + eta * (p.data - old))

        g_final = eta * g
        g_final_norm = torch.linalg.vector_norm(g_final)
        if float(g_final_norm) > self.eps:
            direction = g_final / (g_final_norm + self.eps)
            self._m = (self.beta * m + (1.0 - self.beta) * direction).detach()
        else:
            self._m = m.detach()

        return {
            "actor_opt/cos_phi": float(cos),
            "actor_opt/eta": float(eta),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "beta": self.beta,
            "eta_min": self.eta_min,
            "kappa": self.kappa,
            "m": None if self._m is None else self._m.detach().cpu(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        m = state.get("m")
        self._m = None if m is None else torch.as_tensor(m).detach().clone()

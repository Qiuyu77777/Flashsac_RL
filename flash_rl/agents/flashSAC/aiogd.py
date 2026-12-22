"""AIOGD Scheme A: global return-priority gradient projection (τ=0).

Projects the entropy gradient g_e orthogonal to the return gradient g_r when they
conflict (⟨g_e, g_r⟩ < 0). Does not modify g_r. No EMA / dynamic τ / late-only.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch
from torch import Tensor

# Absolute floors from design / readiness reports (no relative thresholds).
EPS_DENOM: float = 1.0e-12
EPS_R: float = 1.0e-8


def validate_aiogd_runtime(
    *,
    use_amp: bool,
    bc_alpha: float,
    aux_loss_fn: Any,
    actor_opt_ctrl: Any,
    use_compile: Optional[bool] = None,
) -> None:
    """Hard-fail if AIOGD is enabled under unsupported settings. No silent fallback."""
    if use_amp:
        raise RuntimeError(
            "AIOGD requires use_amp=false (AMP + dual autograd.grad not supported)."
        )
    if float(bc_alpha) != 0.0:
        raise RuntimeError(
            f"AIOGD requires actor_bc_alpha=0 (got {bc_alpha})."
        )
    if aux_loss_fn is not None:
        raise RuntimeError(
            "AIOGD requires aux_loss_fn is None (cannot split bc/aux into L_e/L_r)."
        )
    if actor_opt_ctrl is None or getattr(actor_opt_ctrl, "method_name", None) != "kl":
        method = None if actor_opt_ctrl is None else getattr(actor_opt_ctrl, "method_name", type(actor_opt_ctrl).__name__)
        raise RuntimeError(
            f"AIOGD requires actor_opt_method=kl (original KLTrustRegion); got {method!r}."
        )
    if use_compile is True:
        raise RuntimeError(
            "AIOGD requires use_compile=false (compile compatibility not implemented)."
        )


def validate_aiogd_config(cfg: Any) -> None:
    """Config-time checks when aiogd_enabled=True (agent init)."""
    if not bool(getattr(cfg, "aiogd_enabled", False)):
        return
    method = str(getattr(cfg, "actor_opt_method", "none")).lower().strip()
    if method != "kl":
        raise RuntimeError(
            f"AIOGD requires actor_opt_method=kl (got {method!r})."
        )
    if bool(getattr(cfg, "use_amp", False)):
        raise RuntimeError("AIOGD requires use_amp=false.")
    if float(getattr(cfg, "actor_bc_alpha", 0.0)) != 0.0:
        raise RuntimeError(
            f"AIOGD requires actor_bc_alpha=0 (got {cfg.actor_bc_alpha})."
        )
    if bool(getattr(cfg, "use_compile", False)):
        raise RuntimeError("AIOGD requires use_compile=false.")


def optimizer_params(optimizer: torch.optim.Optimizer) -> list[torch.nn.Parameter]:
    """Parameter list in Adam param_groups order (object identity for grad zip)."""
    return [p for g in optimizer.param_groups for p in g["params"]]


def replace_none_grads(
    grads: Sequence[Optional[Tensor]],
    params: Sequence[torch.nn.Parameter],
) -> tuple[list[Tensor], int]:
    """Replace None with zeros_like(p); return (grads, n_unused)."""
    out: list[Tensor] = []
    n_unused = 0
    for g, p in zip(grads, params):
        if g is None:
            out.append(torch.zeros_like(p))
            n_unused += 1
        else:
            out.append(g)
    return out, n_unused


def flatten_grads(grads: Sequence[Tensor]) -> Tensor:
    if not grads:
        return torch.zeros(0, dtype=torch.float32)
    return torch.cat([g.reshape(-1).float() for g in grads])


def unflatten_like(flat: Tensor, like: Sequence[Tensor]) -> list[Tensor]:
    out: list[Tensor] = []
    offset = 0
    for t in like:
        n = t.numel()
        out.append(flat[offset : offset + n].reshape_as(t).to(dtype=t.dtype))
        offset += n
    if offset != flat.numel():
        raise RuntimeError(f"unflatten size mismatch: used {offset}, flat {flat.numel()}")
    return out


def grads_all_finite(grads: Sequence[Tensor]) -> bool:
    for g in grads:
        if not torch.isfinite(g).all():
            return False
    return True


def projection_eta(cos: float, dot: float, mode: str) -> float:
    """Fraction of the conflicting component of g_e to remove.

    G1 full: remove all of it whenever ⟨g_e, g_r⟩<0.
    G2 fixed: remove half of it on any conflict.
    G3 adaptive: remove fraction max(0, -cos).
    G4 severe: remove all of it only when cos < -0.5.
    capped: remove at most half, and only in proportion to the conflict.
    Aligned gradients always keep η=0.
    """
    if dot >= 0.0:
        return 0.0
    key = mode.lower().strip()
    if key in ("full", "g1"):
        return 1.0
    if key in ("fixed", "g2"):
        return 0.5
    if key in ("adaptive", "g3"):
        return float(min(1.0, max(0.0, -cos)))
    if key in ("severe", "g4"):
        return 1.0 if cos < -0.5 else 0.0
    if key == "capped":
        # Full mode deletes the whole conflicting entropy component whenever
        # cos<0. That is the seed that collapsed. Never remove more than half.
        return 0.5 * float(min(1.0, max(0.0, -cos)))
    raise ValueError(f"Unknown aiogd_mode={mode!r}")


def return_priority_project(
    ge_flat: Tensor,
    gr_flat: Tensor,
    *,
    eps: float = EPS_DENOM,
    eps_r: float = EPS_R,
    mode: str = "full",
) -> tuple[Tensor, dict[str, float]]:
    """Return-priority projection of g_e. Does not modify g_r.

    ge* = ge - η (⟨ge,gr⟩ / (||gr||²+ε)) gr, with η from `projection_eta`.
    mode='full' is the historical Scheme A (η=1 on any conflict).
    Non-finite inputs set nan_skip and return ge unchanged.
    """
    ge = ge_flat.float().reshape(-1)
    gr = gr_flat.float().reshape(-1)
    info: dict[str, float] = {
        "aiogd/triggered": 0.0,
        "aiogd/skip_tiny_gr": 0.0,
        "aiogd/nan_skip": 0.0,
    }

    if (not torch.isfinite(ge).all()) or (not torch.isfinite(gr).all()):
        info["aiogd/nan_skip"] = 1.0
        info["aiogd/cos"] = float("nan")
        info["aiogd/norm_e"] = float("nan")
        info["aiogd/norm_r"] = float("nan")
        info["aiogd/norm_e_proj"] = float("nan")
        info["aiogd/norm_final"] = float("nan")
        info["aiogd/resid_dot"] = float("nan")
        info["aiogd/deflect_deg"] = float("nan")
        return ge, info

    dot = torch.dot(ge, gr)
    nr2 = torch.dot(gr, gr)
    ne2 = torch.dot(ge, ge)
    nr = torch.sqrt(nr2.clamp_min(0.0))
    ne = torch.sqrt(ne2.clamp_min(0.0))
    denom_cos = (ne * nr).clamp_min(eps)
    cos = (dot / denom_cos).clamp(-1.0, 1.0)

    info["aiogd/cos"] = float(cos.item())
    info["aiogd/norm_e"] = float(ne.item())
    info["aiogd/norm_r"] = float(nr.item())

    eta = 0.0
    if float(nr.item()) <= float(eps_r):
        ge_star = ge
        info["aiogd/skip_tiny_gr"] = 1.0
    else:
        eta = projection_eta(float(cos.item()), float(dot.item()), mode)
        if eta > 0.0:
            ge_star = ge - (eta * dot / (nr2 + eps)) * gr
            info["aiogd/triggered"] = 1.0
        else:
            ge_star = ge
    info["aiogd/eta"] = float(eta)

    g_final = gr + ge_star
    ne_p = torch.sqrt(torch.dot(ge_star, ge_star).clamp_min(0.0))
    nf = torch.sqrt(torch.dot(g_final, g_final).clamp_min(0.0))
    resid = torch.dot(ge_star, gr)
    # angle between g_final and gr
    denom_def = (nf * nr).clamp_min(eps)
    cos_def = (torch.dot(g_final, gr) / denom_def).clamp(-1.0, 1.0)
    deflect_rad = torch.acos(cos_def)
    deflect_deg = deflect_rad * (180.0 / 3.141592653589793)

    info["aiogd/norm_e_proj"] = float(ne_p.item())
    info["aiogd/norm_final"] = float(nf.item())
    info["aiogd/resid_dot"] = float(resid.item())
    info["aiogd/deflect_deg"] = float(deflect_deg.item())

    if (not torch.isfinite(g_final).all()) or (not torch.isfinite(ge_star).all()):
        info["aiogd/nan_skip"] = 1.0

    return ge_star, info


def apply_aiogd_to_grad_lists(
    ge_list: Sequence[Optional[Tensor]],
    gr_list: Sequence[Optional[Tensor]],
    params: Sequence[torch.nn.Parameter],
    *,
    eps: float = EPS_DENOM,
    eps_r: float = EPS_R,
    mode: str = "full",
) -> tuple[list[Tensor], dict[str, float], bool]:
    """Full Scheme A pipeline on per-parameter grad lists.

    Returns (g_final_list, metrics, should_skip_optimizer).
    ``should_skip_optimizer`` is True on any non-finite ge/gr/g_final.
    """
    ge_z, n_u_e = replace_none_grads(ge_list, params)
    gr_z, n_u_r = replace_none_grads(gr_list, params)
    metrics: dict[str, float] = {
        "aiogd/n_unused_ge": float(n_u_e),
        "aiogd/n_unused_gr": float(n_u_r),
    }

    if (not grads_all_finite(ge_z)) or (not grads_all_finite(gr_z)):
        metrics.update(
            {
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
        )
        # Return zeros only as placeholders; caller must not Adam.step.
        zeros = [torch.zeros_like(p) for p in params]
        return zeros, metrics, True

    ge_flat = flatten_grads(ge_z)
    gr_flat = flatten_grads(gr_z)
    ge_star_flat, proj_info = return_priority_project(
        ge_flat, gr_flat, eps=eps, eps_r=eps_r, mode=mode
    )
    metrics.update(proj_info)

    if metrics.get("aiogd/nan_skip", 0.0) >= 1.0:
        zeros = [torch.zeros_like(p) for p in params]
        return zeros, metrics, True

    g_final_flat = gr_flat + ge_star_flat
    if not torch.isfinite(g_final_flat).all():
        metrics["aiogd/nan_skip"] = 1.0
        zeros = [torch.zeros_like(p) for p in params]
        return zeros, metrics, True

    g_final_list = unflatten_like(g_final_flat, ge_z)
    return g_final_list, metrics, False

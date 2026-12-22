"""Two disjoint experiments. No changes to the original line search."""
import copy
import math
import torch

from .actor_opt.kl import KLTrustRegion
from .actor_opt.common import get_actor_mean_std


def ordered_loss(logp, target, budget):
    """Ordered score plus a rank-one term for the mean read by the actor."""
    p = logp.exp()
    error = p - target.unsqueeze(0)
    d = error[..., :-1].cumsum(-1)
    offset = d.mean(-1, keepdim=True)
    score = d.square().mean() + offset.square().mean()
    # Analytic d(score)/d(logits), ignoring the common 1/(heads * batch).
    with torch.no_grad():
        h = 2 * (d + offset) / d.size(-1)
        v = torch.nn.functional.pad(h.flip(-1).cumsum(-1).flip(-1), (0, 1))
        grad = p * (v - (v * p).sum(-1, keepdim=True))
        base = error.norm()
        size = grad.norm()
        weight = (budget * base / size.clamp_min(1e-12)).clamp_max(20.)
        ratio = weight * size / base.clamp_min(1e-12)
    return weight * score, dict(ordered_score=score.detach(), ordered_weight=weight,
                                ordered_ratio=ratio, mean_abs_gap=offset.abs().mean().detach())


def group_kl(mu, std, old_mu, old_std, fresh):
    # Avoid clamping old variance to 1e-8 when sigma may be exp(-10).
    r = 2 * (std.log() - old_std.log())
    k = 0.5 * (((mu-old_mu)/old_std).square() + (r.expm1()-r)).sum(-1)
    mask = fresh.float().reshape_as(k)
    n = mask.sum()
    m = k.numel() - n
    f = (mask*k).sum()/n.clamp_min(1)
    s = ((1-mask)*k).sum()/m.clamp_min(1)
    avg = k.mean()
    # Worst mix within +/- 0.20 of empirical quota, also covers pool fallback.
    worst = avg + torch.minimum(0.2 + 0*n, m/k.numel())*(f-s).relu()
    worst = worst + torch.minimum(0.2 + 0*n, n/k.numel())*(s-f).relu()
    return torch.stack([worst, avg, f, s])


class PoolKL(KLTrustRegion):
    method_name = "pool_kl"
    handles_normalization = False
    warmup = 10000

    def set_context(self, *, batch, device):
        super().set_context(batch=batch, device=device)
        self.fresh = batch["pool_fresh"]

    @torch.no_grad()
    def run_optimizer_step(self, actor):
        # Original 10k actor updates, including the original final normalization in update.py.
        self.handles_normalization = self.n_updates >= self.warmup
        if not self.handles_normalization:
            info = super().run_optimizer_step(actor)
            self.fresh = None
            info["actor_opt/pool_active"] = 0.
            return info
        opt = actor.optimizer
        params = [p for g in opt.param_groups for p in g["params"]]
        start = [p.clone() for p in params]
        state = copy.deepcopy(opt.state_dict())
        accepted = False
        scale = 1.
        try:
            # Adam updates its moments only once. Trial lengths share this direction.
            opt.step()
            end = [p.clone() for p in params]
            for j in range(self.max_tries):
                if j:
                    torch._foreach_copy_(params, torch._foreach_lerp(start, end, scale))
                actor.normalize_parameters()
                mu, sig = get_actor_mean_std(actor, self._obs)
                worst, avg, fresh, stale = group_kl(
                    mu, sig, self._old_mean, self._old_std, self.fresh).tolist()
                if j == 0:
                    initial = worst
                if not math.isfinite(worst):
                    break
                if worst <= self.kl_threshold:
                    accepted = True
                    break
                scale *= min(.9, math.sqrt(.90*self.kl_threshold/worst))
        finally:
            if not accepted:
                torch._foreach_copy_(params, start)
                opt.load_state_dict(state)
        if not accepted:
            scale = worst = avg = fresh = stale = 0.
        self.n_updates += 1
        self.n_constrained += int(scale < 1)
        self._obs = self._old_mean = self._old_std = self.fresh = None
        return {"actor_opt/"+k:float(v) for k,v in dict(
            kl=avg, pool_active=1., pool_bound=worst, kl_fresh=fresh, kl_stale=stale,
            full_bound=initial if math.isfinite(initial) else -1., alpha=scale,
            kl_tries=j+1, kl_triggered=scale < 1, skipped=not accepted,
            nonfinite=not math.isfinite(initial), kl_under_budget=accepted,
            constrain_rate=self.n_constrained/self.n_updates).items()}

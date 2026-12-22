"""Local KL plus the increase of KL relative to a lagged policy."""
import copy
import math
import torch
from .actor_opt.common import get_actor_mean_std
from .actor_opt.kl import KLTrustRegion


def costs(new, old, lag):
    m,s = new
    u,v = old
    a,b = lag
    r = 2*(s.log()-v.log())
    d = m-u
    local = .5*((d/v).square() + (r.expm1()-r)).sum(-1).mean()
    # KL(new || lag) - KL(old || lag), expanded to avoid subtracting large KLs.
    extra = (d/b)*(2*((u-a)/b)+d/b) + ((v/b).square()-1)*r.expm1()
    drift = .5*(extra + (r.expm1()-r)).sum(-1).mean()
    return torch.stack((local,drift))


def contract(local, drift, budget):
    # Solve a t^2 + b t = 0.9 delta with nonnegative secant excess b.
    a, b = max(0.,local), max(0.,drift-local)
    c = .9*budget
    return min(.9,2*c/max(1e-30,b+math.sqrt(b*b+4*a*c)))


class DriftKL(KLTrustRegion):
    method_name = 'drift_kl'
    warmup = 10000
    handles_normalization = False
    horizon = 3

    def state_dict(self):
        return dict(super().state_dict(), history=getattr(self,'history',[]))

    def load_state_dict(self,state):
        super().load_state_dict(state)
        self.history = state.get('history',[])

    @torch.no_grad()
    def run_optimizer_step(self, actor):
        self.handles_normalization = self.n_updates >= self.warmup
        if not self.handles_normalization:
            info = super().run_optimizer_step(actor)
            info['actor_opt/drift_active'] = 0.
            return info
        opt = actor.optimizer
        params = [p for g in opt.param_groups for p in g['params']]
        start = [p.clone() for p in params]
        old = (self._old_mean,self._old_std)
        if not hasattr(self,'history'):
            self.history = []
        lag = old
        if self.history:
            try:
                # Swap parameters only. Use identical current BN stats in all 3 policies.
                torch._foreach_copy_(params,self.history[0])
                lag = get_actor_mean_std(actor,self._obs)
            finally:
                torch._foreach_copy_(params,start)
        state = copy.deepcopy(opt.state_dict())
        ok = bad = local_hit = drift_hit = False
        t = 1.
        k = drift = 0.
        try:
            opt.step()
            end = [p.clone() for p in params]
            for attempt in range(1,self.max_tries+1):
                if attempt > 1:
                    torch._foreach_copy_(params,torch._foreach_lerp(start,end,t))
                actor.normalize_parameters()
                new = get_actor_mean_std(actor,self._obs)
                k, drift = costs(new,old,lag).tolist()
                if not (math.isfinite(k) and math.isfinite(drift)):
                    bad = True
                    break
                if attempt == 1:
                    local_hit = k > self.kl_threshold
                    drift_hit = drift > self.kl_threshold
                if max(k,drift) <= self.kl_threshold and t>0:
                    ok = True
                    break
                t *= contract(k,drift,self.kl_threshold)
        finally:
            if not ok:
                torch._foreach_copy_(params,start)
                opt.load_state_dict(state)
                t = k = drift = 0.
        self.history = (self.history + [start])[-self.horizon:]
        self.n_updates += 1
        self.n_constrained += int(t<1)
        self._obs = self._old_mean = self._old_std = None
        return {'actor_opt/'+name:float(value) for name,value in dict(
            kl=k,alpha=t,kl_tries=attempt,kl_triggered=t<1,kl_under_budget=ok,
            drift_active=1.,local_hit=local_hit,drift_hit=drift_hit,
            drift_only=drift_hit and not local_hit,drift_increment=drift,
            accepted_bound=max(k,drift),skipped=not ok,nonfinite=bad).items()}

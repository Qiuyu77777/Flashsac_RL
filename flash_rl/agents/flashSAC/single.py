"""One gradient, one Adam update. Measure actual normalized candidate vs post-BN old policy."""
import copy, math
import torch
from .actor_opt.common import get_actor_mean_std
from .actor_opt.kl import KLTrustRegion
from .modes import divergence

class SingleKL(KLTrustRegion):
    method_name='single_kl'
    handles_normalization=True

    @torch.no_grad()
    def run_optimizer_step(self,actor):
        opt=actor.optimizer
        ps=[p for group in opt.param_groups for p in group['params']]
        starts=[p.detach().clone() for p in ps]
        snap=copy.deepcopy(opt.state_dict())
        ref=(self._old_mean,self._old_std)
        assert self.kl_threshold>0 and self.max_tries>=1
        warm=self.n_updates<getattr(self,'warmup',0)
        accepted=False
        scale=1.
        proposal=0.
        try:
            opt.step()
            for trial in range(1,self.max_tries+1):
                if trial==1:
                    ends=[p.detach().clone() for p in ps]
                else:
                    torch._foreach_copy_(ps,torch._foreach_lerp(starts,ends,scale))
                actor.normalize_parameters()
                observed=get_actor_mean_std(actor,self._obs)
                kl=divergence(observed,ref).item()
                if not math.isfinite(kl):
                    raise FloatingPointError('nonfinite candidate KL')
                if trial==1:
                    proposal=kl
                if kl<=self.kl_threshold or (warm and trial==self.max_tries):
                    accepted=True
                    break
                # Trust the local quadratic prediction only as a proposal.
                scale=max(self.alpha_min,scale*self.shrink) if warm else scale*math.sqrt(.9*self.kl_threshold/kl)
        finally:
            if not accepted:
                torch._foreach_copy_(ps,starts)
                opt.load_state_dict(snap)
                scale=kl=0.
            self._old_mean=self._old_std=self._obs=None
        self.n_updates+=1
        self.n_constrained+=int(scale<1.)
        return {'actor_opt/'+k:float(v) for k,v in dict(
            kl=kl,alpha=scale,kl_triggered=scale<1.,kl_tries=trial,
            kl_under_budget=accepted and kl<=self.kl_threshold,warming=warm,warm_violation=warm and kl>self.kl_threshold,skipped=not accepted,full_kl=proposal,
            below_eighth=0.<scale<.125,accepted_violation=(not warm) and kl>self.kl_threshold,
            n_constrained_cum=self.n_constrained,constrain_rate=self.n_constrained/self.n_updates,
            extra_forwards=trial).items()}

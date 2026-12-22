"""Deployment-aware Actor estimates and a separate joint KL line search."""
import copy
import math
import torch
from .actor_opt.common import get_actor_mean_std
from .actor_opt.kl import KLTrustRegion
from ..utils.distribution import safe_tanh_log_det_jacobian


def divergence(new,old):
    m,s = new
    u,v = old
    r = 2*(s.log()-v.log())
    return .5*(((m-u)/v).square()+(r.expm1()-r)).sum(-1).mean()


def aligned(g,h):
    # Weighted sum with the deployment gradient limited to the training norm.
    # This keeps the auxiliary contribution bounded even with large BN Jacobians.
    a,b=g.norm(),h.norm()
    scale=a/b.clamp_min(1.e-12)
    ok=torch.isfinite(scale) & torch.isfinite(b) & (b>1.e-12)
    aux=torch.where(ok,h*scale,g)
    out=.75*g+.25*aux
    def cos(x,y):
        return torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1e-20)
    return out,{'mode/cos':cos(g,aux),'mode/cos_after':cos(out,aux),
                'mode/fallback':(~ok).float(),'mode/grad_ratio':out.norm()/a.clamp_min(1.e-12)}


class DualMode(KLTrustRegion):
    # All optimizer and KL hooks are inherited from original KL.
    warmup=10000
    dual_mode=True

    def losses(self,actor,critic,batch,obs_all,temp):
        train=actor.network.get_mean_and_std(obs_all,training=True)
        m,s=[v.chunk(2)[0] for v in train]
        # Same shape and random stream as Normal.rsample on current + next states
        noise=torch.empty_like(train[0]).normal_().chunk(2)[0]
        u,v=actor.network.get_mean_and_std(batch['actor_observation'],training=False)
        def branch(mean,std):
            raw=mean+noise*std
            a=raw.tanh()
            lp=(-.5*(noise.square()+math.log(2*math.pi))-std.log()
                -safe_tanh_log_det_jacobian(raw)).sum(-1)
            qs,_=critic(observations=batch['observation'],actions=a,training=False)
            term=temp*lp-torch.minimum(qs[0],qs[1])
            weight=batch.get('sample_weight')
            if weight is not None:
                term=term*weight.reshape(-1)
            return term.mean(),lp,a
        base,lp,a=branch(m,s)
        deployed,_,_=branch(u,v)
        with torch.no_grad():
            diagnostics={'mode/active':1.,'mode/kl':divergence((m,s),(u,v)),
                'mode/action_rms':(m.tanh()-u.tanh()).square().mean().sqrt(),
                'mode/inference_loss':deployed.detach()}
        return base,deployed,lp,a,diagnostics

    def backward_both(self,actor,base,deployed):
        params=[p for p in actor.network.parameters() if p.requires_grad]
        def vec(loss):
            return torch.cat([g.flatten() for g in torch.autograd.grad(loss,params)])
        result,info=aligned(vec(base),vec(deployed))
        for p,x in zip(params,result.split([p.numel() for p in params])):
            p.grad=x.view_as(p)
        return info


class JointKL(KLTrustRegion):
    method_name='joint_kl'
    warmup=10000
    handles_normalization=False

    @torch.no_grad()
    def before_training_forward(self,actor,batch):
        self.handles_normalization=self.n_updates>=self.warmup
        if self.handles_normalization:
            self.previous=get_actor_mean_std(actor,batch['actor_observation'])
            self.stats=[b for name,b in actor.network.named_buffers()
                        if name.endswith(('running_mean','running_var'))]
            assert self.stats
            self.saved=[b.clone() for b in self.stats]

    @torch.no_grad()
    def run_optimizer_step(self,actor):
        if not self.handles_normalization:
            info=super().run_optimizer_step(actor)
            info['actor_opt/joint_active']=0.
            return info
        # after_backward took the post-BN/pre-Adam snapshot in inference mode.
        middle=(self._old_mean,self._old_std)
        opt=actor.optimizer
        ps=[p for g in opt.param_groups for p in g['params']]
        start=[p.clone() for p in ps]
        updated=[b.clone() for b in self.stats]
        state=copy.deepcopy(opt.state_dict())
        accepted=bad=False
        t=1.
        full=weights=bn=0.
        try:
            opt.step()
            end=[p.clone() for p in ps]
            for attempt in range(1,self.max_tries+1):
                if attempt>1:
                    torch._foreach_copy_(ps,torch._foreach_lerp(start,end,t))
                    torch._foreach_copy_(self.stats,torch._foreach_lerp(self.saved,updated,t))
                actor.normalize_parameters()
                new=get_actor_mean_std(actor,self._obs)
                val=divergence(new,self.previous)
                if attempt==1:
                    full,weights,bn=torch.stack([val,divergence(new,middle),
                                               divergence(middle,self.previous)]).tolist()
                    k=full
                else:
                    k=val.item()
                if not all(map(math.isfinite,(k,weights,bn))):
                    bad=True
                    break
                if k<=self.kl_threshold and t>0:
                    accepted=True
                    break
                t*=min(.9,math.sqrt(.9*self.kl_threshold/max(k,1e-30)))
        finally:
            if not accepted:
                torch._foreach_copy_(ps,start)
                torch._foreach_copy_(self.stats,self.saved)
                opt.load_state_dict(state)
                t=k=0.
            self.previous=self.stats=self.saved=None
            self._obs=self._old_mean=self._old_std=None
        self.n_updates+=1
        self.n_constrained+=int(t<1.)
        return {'actor_opt/'+name:float(v) for name,v in dict(
            kl=k,alpha=t,kl_tries=attempt,kl_triggered=t<1.,kl_under_budget=accepted,
            joint_active=1.,accepted_bound=k,skipped=not accepted,nonfinite=bad,
            proposal_joint=full,proposal_weights=weights,bn_only=bn,
            missed=weights<=self.kl_threshold<full,
            cancelled=full<=self.kl_threshold<weights).items()}

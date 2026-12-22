"""A+C pool-wise variance choice for two-action pathwise SAC gradients."""
import math
import torch
from ..utils.distribution import safe_tanh_log_det_jacobian
from .actor_opt.kl import KLTrustRegion


def energies(h):
    # h: [eps, -eps, z, -z] x states x gradient components
    p, m, q, n = h.unbind()
    even = ((p+m-q-n)*.5).square().sum(-1)*.5
    odd = ((p-m).square()+(q-n).square()).sum(-1)*.125
    return torch.stack([even, odd], -1)


def probe(critic, obs, mu, sig, e, z, temp):
    # Critic has frozen parameters and frozen BN. No higher-order graph.
    noise = torch.stack((e,-e,z,-z))
    raw = (mu.detach()+sig.detach()*noise).requires_grad_()
    actions = raw.tanh()
    qs, _ = critic(observations=obs.repeat(4,1),
                   actions=actions.flatten(0,1), training=False)
    du, = torch.autograd.grad(-qs.amin(0).sum(), raw)
    with torch.no_grad():
        loc = sig.detach()*(du + 2*temp*actions)
        scale = (noise*loc-temp)/math.sqrt(2.)
        return torch.cat((loc,scale),-1)


class ParitySampler(KLTrustRegion):
    # Inherit the unmodified kl optimizer. Only the loss estimator is new.
    warmup = 10000
    period = 128

    def state_dict(self):
        return dict(super().state_dict(), parity=getattr(self, 'ema', None))

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.ema = state.get('parity')

    def draw_pair(self, actor, actor_obs_all, batch, critic, temp):
        mu_all, sig_all = actor.network.get_mean_and_std(actor_obs_all, training=True)
        mu, sig = mu_all.chunk(2)[0], sig_all.chunk(2)[0]
        fresh = batch['pool_fresh'].reshape(-1).bool()
        if getattr(self,'ema',None) is None:
            self.ema = mu.new_zeros((2,2))
        self.ema = self.ema.to(mu.device)
        # This choice uses previous probes only, prior to seeing this noise.
        use = self.ema[:,1] > self.ema[:,0]
        mask = torch.where(fresh,use[0],use[1])
        # Same shape as the original Normal.rsample() including next states.
        e, z = torch.empty_like(mu_all).normal_().chunk(2)
        noise = torch.stack((e, torch.where(mask[:,None],-e,z)))
        raw = mu + sig*noise
        lp = (-.5*(noise.square()+math.log(2*math.pi))-sig.log()
              -safe_tanh_log_det_jacobian(raw)).sum(-1)
        if (self.n_updates-self.warmup) % self.period == 0:
            h = probe(critic,batch['observation'],mu,sig,e,z,temp)
            v = energies(h)
            weights = torch.stack([fresh,~fresh]).float()
            counts = weights.sum(1,keepdim=True)
            stats = (weights @ v)/counts.clamp_min(1)
            rate = torch.where(self.ema.sum(1,keepdim=True)>0,.1,1.)
            valid = (counts>0) & torch.isfinite(stats).all(1,keepdim=True)
            self.ema = torch.where(valid, self.ema.lerp(stats,rate), self.ema)
        out = {'parity/active':1., 'parity/mirror':mask.float().mean()}
        for i,name in enumerate(('fresh','stale')):
            out['parity/'+name+'_odd_share'] = self.ema[i,1]/self.ema[i].sum().clamp_min(1e-20)
            out['parity/'+name+'_mirror'] = use[i].float()
        return raw.tanh().flatten(0,1), lp, out

"""Calibrate temperature from the deployment policy's conditional action spread."""
import math
import numpy as np
import torch
from .actor_opt.kl import KLTrustRegion
from ..utils.distribution import safe_tanh_log_det_jacobian as jac

@torch.no_grad()
def gap(mu,s,z,w):
    u=mu[...,None]+s[...,None]*z
    log_power=(s.log()+jac(u)@w).mean()
    rms=((u.tanh()-mu.tanh()[...,None]).square()@w).mean().sqrt()
    excess=(rms.clamp_min(1e-10).log()-log_power).clamp(0.,math.log(2.))
    return rms,log_power.exp(),excess

class CalibratedTemperature(KLTrustRegion):
    # No optimizer override. Training and line search are exactly the original KL algorithm.
    def after_backward(self,actor):
        info=super().after_backward(actor)
        x=self._old_mean
        if not hasattr(self,'quad'):
            z,w=np.polynomial.hermite.hermgauss(7)
            self.quad=[torch.as_tensor(v,device=x.device,dtype=x.dtype) for v in (z*math.sqrt(2),w/math.sqrt(math.pi))]
        rms,power,delta=gap(x,self._old_std,*self.quad)
        shift=.25*x.shape[-1]*delta if self.n_updates>=self.warmup else torch.zeros_like(delta)
        info.update({'precision/rms':rms,'precision/equiv':power,'precision/shift':shift})
        return info

"""Schedules in environment steps, leaving the Critic and temperature LR untouched."""
import math


def progress(step, start, end):
    if end <= start:
        raise ValueError((start,end))
    u=max(0., min(1., (step-start)/(end-start)))
    return .5-.5*math.cos(math.pi*u)


def policy_lr(step, cfg, original):
    # LambdaLR(0) is used at the first policy update. One update per two interactions.
    if not cfg.early_lr_end:
        return original(step)
    x=cfg.buffer_min_length+cfg.actor_update_period*step
    if x<=cfg.early_start:
        return original(step)
    anchor=(cfg.early_start-cfg.buffer_min_length)//cfg.actor_update_period
    f=progress(x,cfg.early_start,cfg.early_lr_end)
    return original(anchor)*(1.-f)+cfg.learning_rate_end*f


def budget(x,cfg):
    if not cfg.early_kl_end:
        return cfg.actor_opt_kl_threshold
    f=progress(x,cfg.early_start,cfg.early_kl_end)
    return cfg.actor_opt_kl_threshold*(cfg.early_kl_floor/cfg.actor_opt_kl_threshold)**f


def entropy_shift(x,raw,cfg):
    # positive shift lowers the negative target; matched constant-shift control
    if cfg.early_entropy_end:
        f=progress(x,cfg.early_start,cfg.early_entropy_end)
        return f*(1.0 if cfg.early_fixed else raw)
    return raw


def check(cfg):
    if not any((cfg.early_kl_end,cfg.early_lr_end,cfg.early_entropy_end,cfg.early_fixed)):
        return
    if not cfg.enable_fresh_stale_mixing or not cfg.enable_age_weighted_sampling:
        raise ValueError('A+C required')
    if cfg.early_kl_end and (cfg.actor_opt_method!='single_kl' or cfg.precision_control
                            or not 0.<cfg.early_kl_floor<cfg.actor_opt_kl_threshold):
        raise ValueError('KL arms must use SingleKL without Precision')
    if cfg.early_entropy_end and not (cfg.precision_control and cfg.actor_opt_method=='kl'):
        raise ValueError('Precision arms must use historical KL')
    if cfg.early_fixed and not cfg.early_entropy_end:
        raise ValueError('missing entropy schedule')
    if cfg.early_start!=cfg.buffer_min_length+cfg.study_warmup*cfg.actor_update_period:
        raise ValueError('warmup clock mismatch')
    for end in (cfg.early_lr_end,cfg.early_kl_end,cfg.early_entropy_end):
        if end and end<=cfg.early_start:
            raise ValueError('invalid end')

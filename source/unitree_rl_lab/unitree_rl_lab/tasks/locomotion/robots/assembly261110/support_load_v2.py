"""Opt-in single-term load-transfer experiment; accepted physics is unchanged."""
import torch
from . import rewards as rw
def load_score(force_z,stance):
 force=force_z.clamp(min=0)
 total=force.sum(1,keepdim=True)
 fraction=force/total.clamp(min=.01)
 target=stance.float()/stance.float().sum(1,keepdim=True).clamp(min=1)
 error=(fraction-target).square().sum(1)
 supported=(total[:,0]/8.86116).clamp(0,1)
 return torch.exp(-4*error)*supported
def support_load(env):
 force=env.scene['contact_forces'].data.net_forces_w[:,rw.foot_ids(env)[1],2]
 desired=rw.gait_state(env)>=.45
 return load_score(force,desired)*rw.moving(env)
def configure(cfg):
 cfg.rewards.gait.func=support_load
 cfg.rewards.gait.weight=2.

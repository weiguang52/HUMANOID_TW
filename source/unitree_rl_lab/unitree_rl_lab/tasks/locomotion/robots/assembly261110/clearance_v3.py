"""Explicit clearance experiment over support_load_v2; no physics/action changes."""
import torch,math
from . import rewards as rw
from .support_load_v2 import configure as support_configure
def clearance_score(height,target,force_z,swing):
 # Positive clearance is required. At ground height reward is exactly zero.
 progress=(height.clamp(min=0)/target.clamp(min=.005)).clamp(0,1)
 unloading=(1-force_z.clamp(min=0)/.3).clamp(0,1)
 score=progress*torch.exp(-((height-target)/.015)**2)*unloading*swing
 return score.sum(1)/swing.sum(1).clamp(min=1)
def true_clearance(env, linear_threshold=.025):
 phase=rw.gait_state(env);swing=phase<.45
 target=.02*torch.sin(math.pi*(phase/.45).clamp(0,1))
 force=env.scene['contact_forces'].data.net_forces_w[:,rw.foot_ids(env)[1],2]
 return clearance_score(rw.sole_heights(env),target,force,swing)*rw.moving(env, linear_threshold)
def configure(cfg):
 support_configure(cfg)
 cfg.rewards.clearance.func=true_clearance
 cfg.rewards.clearance.weight=2.

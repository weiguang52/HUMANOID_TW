"""Single linear-reward anisotropy experiment over clearance_v3."""
import torch
from . import runtime as rt
from .clearance_v3 import configure as clearance_configure
def track_linear(env):
 c=env.command_manager.get_command('base_velocity')
 error=rt.true_velocity(env)[:,:2]-c[:,:2]
 return torch.exp(-(error[:,0]/.08).square()-(error[:,1]/.04).square())
def configure(cfg):
 clearance_configure(cfg)
 cfg.rewards.linear.func=track_linear

"""Approved mass-v2 experiment: only XY reward arithmetic differs from lateral_v4."""
import torch
from . import runtime as rt
from .lateral_v4 import configure as lateral_configure

def track_linear(env):
 c=env.command_manager.get_command('base_velocity')
 error=rt.true_velocity(env)[:,:2]-c[:,:2]
 return .5*torch.exp(-(error[:,0]/.08).square())+.5*torch.exp(-(error[:,1]/.04).square())

def configure(cfg):
 lateral_configure(cfg)
 cfg.rewards.linear.func=track_linear

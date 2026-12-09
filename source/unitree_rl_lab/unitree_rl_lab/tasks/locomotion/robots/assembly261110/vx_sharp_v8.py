import torch
from .yaw_cmd_v7 import configure as v7_configure
from . import runtime as rt
def track_linear(env):
 c=env.command_manager.get_command('base_velocity')
 e=rt.true_velocity(env)[:,:2]-c[:,:2]
 return .5*torch.exp(-(e[:,0]/.05).square())+.5*torch.exp(-(e[:,1]/.04).square())
def configure(cfg):
 v7_configure(cfg)
 cfg.rewards.linear.func=track_linear

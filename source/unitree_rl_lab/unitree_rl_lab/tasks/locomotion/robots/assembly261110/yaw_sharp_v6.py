import torch
from .axis_decomposed_v5 import configure as v5_configure
def track_yaw(env):
 c=env.command_manager.get_command('base_velocity')
 return torch.exp(-(env.scene['robot'].data.root_ang_vel_b[:,2]-c[:,2]).square()/.15**2)
def configure(cfg):
 v5_configure(cfg)
 cfg.rewards.yaw.func=track_yaw

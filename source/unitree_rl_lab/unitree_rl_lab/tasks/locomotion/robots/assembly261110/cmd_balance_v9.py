from .yaw_sharp_v6 import configure as v6_configure
def configure(cfg):
 v6_configure(cfg)
 cfg.commands.base_velocity.rel_heading_envs=.65

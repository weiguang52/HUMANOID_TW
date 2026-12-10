from .cmd_balance_v9 import configure as v9_configure
def configure(cfg):
 v9_configure(cfg)
 cfg.rewards.yaw.weight=2.15

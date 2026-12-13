"""V14 with a lower probability of sampling a standing command."""
from . import v14_stand_clear as v14

def configure(cfg):
    v14.configure(cfg)
    before = cfg.to_dict()
    assert not hasattr(cfg, 'moving_linear_threshold')
    cfg.commands.base_velocity.rel_standing_envs = .1
    after = cfg.to_dict()
    assert before['commands']['base_velocity'].pop('rel_standing_envs') == .3
    assert after['commands']['base_velocity'].pop('rel_standing_envs') == .1
    assert before == after

def check(env):
    assert env.cfg.commands.base_velocity.rel_standing_envs == .1
    return v14.check(env)

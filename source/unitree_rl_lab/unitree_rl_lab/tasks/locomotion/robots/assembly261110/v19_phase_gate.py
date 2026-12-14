"""V14 with a command-only phase mask."""
from . import runtime as rt, rewards as rw, v14_stand_clear as base

def gated_phase(env):
    return rt.phase(env)*rw.moving(env)[:,None].float()

def configure(cfg):
    base.configure(cfg)
    before=cfg.to_dict()
    for group in ('policy','critic'):
        term=getattr(cfg.observations,group).phase
        assert term.func is rt.phase
        term.func=gated_phase
    after=cfg.to_dict()
    for group in ('policy','critic'):
        assert before['observations'][group]['phase'].pop('func') != after['observations'][group]['phase'].pop('func')
    assert before==after and cfg.commands.base_velocity.rel_standing_envs==.3
    assert not hasattr(cfg,'moving_linear_threshold')

check=base.check

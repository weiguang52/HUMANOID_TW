"""V14 with a narrower speed deadband and half stationary load score."""
import torch
from . import rewards as rw
from .v14_stand_clear import configure as baseline, score

SPEED = .015

def weighted(force, phase, moving):
    return score(force, phase, moving) * torch.where(moving, 1., .5)

def support_load(env):
    force = env.scene['contact_forces'].data.net_forces_w[:, rw.foot_ids(env)[1], 2]
    return weighted(force, rw.gait_state(env), rw.moving(env, SPEED))

def configure(cfg):
    baseline(cfg)
    before = cfg.to_dict()
    assert not cfg.rewards.clearance.params
    cfg.rewards.gait.func = support_load
    cfg.rewards.clearance.params = {'linear_threshold': SPEED}
    after = cfg.to_dict()
    for term, field in [('gait','func'), ('clearance','params')]:
        assert before['rewards'][term].pop(field) != after['rewards'][term].pop(field)
    assert before == after
    assert cfg.rewards.gait.weight == 2. and cfg.rewards.clearance.weight == 3.

def check(env):
    from types import SimpleNamespace
    commands = torch.tensor([[0.,0.,0.],[.015,0.,0.],[.0151,0.,0.],[0.,.02,0.],
                             [.05,0.,0.],[0.,0.,.1],[0.,0.,-.101]])
    mock = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda _: commands))
    assert rw.moving(mock,SPEED).tolist() == [False,False,True,True,True,False,True]
    assert rw.moving(mock).tolist() == [False,False,False,False,True,False,True]
    force = torch.tensor([[5.,5.],[10.,0.],[0.,10.],[0.,0.]])
    phase = torch.tensor([[.125,.625]]).repeat(4,1)
    moving = torch.zeros(4,dtype=torch.bool)
    s = weighted(force,phase,moving)
    assert torch.equal(s, .5*score(force,phase,moving))
    assert torch.equal(weighted(force,phase,~moving), score(force,phase,~moving))
    assert torch.isfinite(support_load(env)).all()
    return s.tolist()

"""V14 with one shared speed threshold for both active gait rewards."""
from types import SimpleNamespace
import torch
from . import rewards as rw, v14_stand_clear as v14

def configure(cfg):
    v14.configure(cfg)
    before = cfg.to_dict()
    assert getattr(cfg, 'moving_linear_threshold', .025) == .025
    cfg.moving_linear_threshold = .015
    after = cfg.to_dict()
    assert after.pop('moving_linear_threshold') == .015 and before == after
    assert cfg.rewards.gait.func is v14.support_load
    assert cfg.rewards.gait.weight == 2. and cfg.rewards.clearance.weight == 3.
    assert not cfg.rewards.clearance.params

def check(env):
    commands = torch.tensor([[0.,0.,0.],[.015,0.,0.],[.0151,0.,0.],[0.,.02,0.],
                             [.05,0.,0.],[0.,0.,.1],[0.,0.,-.101]])
    mock = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda _: commands))
    assert rw.moving(mock).tolist() == [False,False,False,False,True,False,True]
    mock.cfg = env.cfg
    assert rw.moving(mock).tolist() == [False,False,True,True,True,False,True]
    return v14.check(env)

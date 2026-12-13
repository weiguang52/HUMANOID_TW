"""V14 with a two-scale forward tracking kernel only."""
import torch
from . import runtime as rt, v14_stand_clear as v14

def score(error):
    x,y = error.unbind(1)
    vx = .4 * torch.exp(-(x/.10).square()) + .6 * torch.exp(-(x/.04).square())
    return .5 * vx + .5 * torch.exp(-(y/.04).square())

def track_linear(env):
    cmd = env.command_manager.get_command('base_velocity')
    return score(rt.true_velocity(env)[:,:2] - cmd[:,:2])

def configure(cfg):
    v14.configure(cfg)
    before = cfg.to_dict()
    cfg.rewards.linear.func = track_linear
    after = cfg.to_dict()
    assert before['rewards']['linear'].pop('func') != after['rewards']['linear'].pop('func')
    assert before == after
    assert not hasattr(cfg,'moving_linear_threshold')
    assert cfg.commands.base_velocity.rel_standing_envs == .30

def check(env):
    x = torch.tensor([0.,.05,.2],dtype=torch.float64,requires_grad=True)
    values = 3*score(torch.stack((x,torch.zeros_like(x)),1))
    old = 1.5*(1+torch.exp(-(x/.08).square()))
    ratio = torch.autograd.grad(values.sum(),x)[0][2]/torch.autograd.grad(old.sum(),x)[0][2]
    assert values[0] == old[0] == 3 and 2.4 < ratio < 2.5
    assert .84 < 3-values[1] < .85
    return v14.check(env)

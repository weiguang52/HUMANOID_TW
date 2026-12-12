"""V11 with balanced stationary loading and stronger moving clearance."""
import torch
from . import rewards as rw
from .support_load_v2 import load_score, support_load as original
from .yaw_weight_v11 import configure as baseline

def score(force, phase, moving):
    desired = (phase >= .45) | (~moving[:, None])
    return load_score(force, desired)

def support_load(env):
    force = env.scene['contact_forces'].data.net_forces_w[:, rw.foot_ids(env)[1], 2]
    return score(force, rw.gait_state(env), rw.moving(env))

def configure(cfg):
    baseline(cfg)
    before = cfg.to_dict()
    assert cfg.rewards.gait.func is original and cfg.rewards.gait.weight == 2.
    assert cfg.rewards.clearance.weight == 2.
    assert cfg.rewards.linear.weight == 3. and cfg.rewards.yaw.weight == 2.15
    assert cfg.commands.base_velocity.rel_heading_envs == .65
    cfg.rewards.gait.func = support_load
    cfg.rewards.clearance.weight = 3.
    after = cfg.to_dict()
    for term, field in [('gait','func'), ('clearance','weight')]:
        assert before['rewards'][term].pop(field) != after['rewards'][term].pop(field)
    assert before == after

def check(env):
    force = torch.tensor([[5.,5.],[10.,0.],[0.,10.],[0.,0.]])
    phase = torch.tensor([[.125,.625]]).repeat(4,1)
    moving = torch.zeros(4,dtype=torch.bool)
    s = score(force,phase,moving)
    assert s[0] > .999 and s[1] < .14 and s[2] < .14 and s[3] == 0
    assert torch.equal(score(force,phase,~moving), load_score(force,phase>=.45))
    mask = rw.moving(env)
    assert torch.equal(original(env)[mask], support_load(env)[mask])
    return s.tolist()

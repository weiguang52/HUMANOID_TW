"""Signed sole separation, training only."""
import torch
from isaaclab.managers import RewardTermCfg
from . import runtime as rt, rewards as rw, v25_vel_sym as base
from .v25_vel_sym import check, configure_agent, AUGMENT

def centers(env):
    data = env.scene['robot'].data
    ids = rw.foot_ids(env)[0]
    pos = data.body_link_pos_w[:, ids]
    if not hasattr(env, '_sole_centroids'):
        env._sole_centroids = pos.new_tensor(rt.CONTRACT['corners']).mean(1)
    offsets = rw.quat_apply(data.body_link_quat_w[:, ids].reshape(-1,4),
                            env._sole_centroids.expand_as(pos).reshape(-1,3))
    return pos + offsets.reshape_as(pos)

def lateral(diff, yaw):
    return -yaw.sin()*diff[:,0] + yaw.cos()*diff[:,1]

def feet_too_near(env, min_dist: float):
    c = centers(env)
    yaw = rt.heading_from_quat(env.scene['robot'].data.root_quat_w)
    return (min_dist-lateral(c[:,0]-c[:,1], yaw)).clamp_min(0.)

def configure(cfg):
    base.configure(cfg)
    before = cfg.to_dict()
    if not cfg.eval_mode:
        cfg.rewards.feet_too_near = RewardTermCfg(func=feet_too_near, weight=-50., params={'min_dist':.042})
    after = cfg.to_dict()
    if not cfg.eval_mode:
        assert 'feet_too_near' not in before['rewards']
        assert after['rewards'].pop('feet_too_near')['weight'] == -50.
    assert before == after

def audit(env):
    c = centers(env)
    yaw = rt.heading_from_quat(env.scene['robot'].data.root_quat_w)
    d = lateral(c[:,0]-c[:,1],yaw)
    assert d.min()>.045 and not feet_too_near(env,.042).any(), (d.min(),d.max())
    gen = torch.Generator(device=d.device).manual_seed(26)
    a = torch.rand(d.shape,device=d.device,generator=gen)*2*torch.pi-torch.pi
    delta = (c[0,0]-c[0,1]).expand(len(d),3)
    zero = a*0
    q = rt.quat_from_euler_xyz(zero,zero,a)
    rotated = rw.quat_apply(q,delta)
    y = rt.heading_from_quat(rt.quat_mul(q,env.scene['robot'].data.root_quat_w[:1].expand(len(d),4)))
    err = (lateral(rotated,y)-d[0]).abs().max()
    ex = torch.randn((len(d),3),device=d.device,generator=gen)*.04
    mirror = -ex*ex.new_tensor([1,-1,1])
    residual = ((.042-lateral(ex,a)).relu()-(.042-lateral(mirror,-a)).relu()).abs().max()
    assert max(err,residual)<1e-6
    return dict(min_m=d.min().item(),max_m=d.max().item(),rotation=err.item(),mirror=residual.item())

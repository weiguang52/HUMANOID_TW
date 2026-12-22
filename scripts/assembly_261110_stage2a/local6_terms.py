# Included in the generated task after Isaac Lab startup.
import torch
from isaaclab.utils.math import quat_apply_inverse


def errors(env):
    i = index(env)
    d = env.scene["robot"].data
    dz = d.root_pos_w[:,2] - env.scene.env_origins[:,2] - env.ref["root"][i,2]
    dq = d.joint_pos[:,rt.joint_ids(env)] - env.ref["q"][i]
    return i,d,dz,dq


def track(env):
    i,d,dz,dq = errors(env)
    dv = d.joint_vel[:,rt.joint_ids(env)] - env.ref["v"][i]
    ref = env.ref["target"][i,120:]
    dg = d.projected_gravity_b - ref[:,:3]
    ds = d.root_lin_vel_b[:,:2] - ref[:,4:6]
    dw = d.root_ang_vel_b[:,2] - ref[:,9]
    offset = d.body_link_pos_w[:,env.key_ids] - d.root_pos_w[:,None,:]
    local = quat_apply_inverse(d.root_quat_w[:,None,:].expand(-1,5,-1), offset)
    key = local - env.ref["local_keys"][i]
    return (5*torch.exp(-dq.square().mean(1)/.008)
            + torch.exp(-dv.square().mean(1)/4)
            + 2*torch.exp(-dg.square().sum(1)/.02)
            + torch.exp(-dz.square()/.0004)
            + 1.5*torch.exp(-ds.square().sum(1)/.02)
            + torch.exp(-dw.square()/.25)
            + 3*torch.exp(-key.square().sum(2)/.0016).mean(1))


def deviation(env):
    _,_,dz,dq = errors(env)
    return (dz.abs()>.08) | (dq.square().mean(1)>.09)

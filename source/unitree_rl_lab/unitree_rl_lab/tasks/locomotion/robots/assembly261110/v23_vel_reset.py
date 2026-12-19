"""Training-only initial tilt and planar velocity with v20 evaluation."""
import math
import torch
from . import runtime as rt
from . import v20_phase_gate_yaw235 as baseline

def reset_root(env, env_ids):
    if env.cfg.eval_mode:
        return rt.reset_root(env, env_ids)
    robot = env.scene['robot']
    root = robot.data.default_root_state[env_ids].clone()
    root[:, :3] += env.scene.env_origins[env_ids]
    yaw = root.new_empty(len(env_ids)).uniform_(-math.pi, math.pi)
    roll, pitch = root.new_empty(2, len(env_ids)).uniform_(-.05, .05)
    delta = rt.quat_from_euler_xyz(roll, pitch, yaw)
    root[:, 3:7] = rt.quat_mul(delta, root[:, 3:7])
    root[:, 7:9].uniform_(-.04, .04)
    root[:, 9:] = 0
    robot.write_root_state_to_sim(root, env_ids=env_ids)

def configure(cfg):
    baseline.configure(cfg)
    expected = cfg.to_dict()
    assert cfg.rewards.orientation.weight == -2.
    assert cfg.events.root.func is rt.reset_root
    if not cfg.eval_mode:
        for name, old, new in [('linear',3.,3.5), ('yaw',2.35,2.65)]:
            assert expected['rewards'][name]['weight'] == old
            expected['rewards'][name]['weight'] = new
            getattr(cfg.rewards, name).weight = new
        cfg.events.root.func = reset_root
        expected['events']['root']['func'] = cfg.to_dict()['events']['root']['func']
    assert cfg.to_dict() == expected

def audit(env, play):
    from types import SimpleNamespace as NS
    from isaaclab.utils.math import quat_conjugate, euler_xyz_from_quat
    ids = torch.arange(512, device=env.device)
    default = env.scene['robot'].data.default_root_state[ids]
    scene = type('Scene', (dict,), {})()
    scene.env_origins = env.scene.env_origins[ids]
    states = []
    scene['robot'] = NS(data=NS(default_root_state=default),
        write_root_state_to_sim=lambda root,env_ids: states.append(root))
    for cfg in (env.cfg,play):
        cfg.events.root.func(NS(cfg=cfg,scene=scene,device=env.device),ids)
    train, test = states
    assert play.eval_mode and play.events.root.func is rt.reset_root
    rt.reset_root(NS(cfg=play,scene=scene,device=env.device),ids)
    assert torch.equal(test,states[-1]) and not test[:,7:].any()
    error = (test[:,3:7]-default[:,3:7]).abs().max().item()
    assert error < 1e-6, error
    q = rt.quat_mul(train[:,3:7],quat_conjugate(default[:,3:7]))
    r,p,_ = euler_xyz_from_quat(q)
    values = torch.stack([torch.atan2(x.sin(),x.cos()) for x in (r,p)] + [train[:,7],train[:,8]])
    limits = values.new_tensor([.05,.05,.04,.04])
    assert (values.abs().amax(1)<=limits+1e-6).all() and not train[:,9:].any()
    assert (values.std(1)>limits*.45).all()
    return dict(eval_quat_error=error,std_roll_pitch_vx_vy=values.std(1).tolist(),eval_zero=True)

check = baseline.check

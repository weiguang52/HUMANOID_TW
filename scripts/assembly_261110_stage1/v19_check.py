import numpy as np
import torch
from s2s_adapter import Adapter

def alignment(env,rt):
    cmd=env.command_manager.get_command('base_velocity')
    n=16
    old=cmd[:n].clone()
    offsets=env._phase_offsets
    saved=offsets[:n].clone()
    assert not env.episode_length_buf[:n].any()
    try:
        cmd[:n]=0
        cmd[8:n,0]=.05
        offsets[:n]=torch.arange(n,device=env.device)%8/8
        terms=env.observation_manager._group_obs_term_cfgs['policy']
        noise=[c.noise for c in terms]
        try:
            for c in terms:c.noise=None
            obs=env.observation_manager.compute_group('policy')[:n].cpu().numpy()
        finally:
            for c,v in zip(terms,noise):c.noise=v
        ids=rt.joint_ids(env)
        s=rt.sensors(env).read()[:n]
        sensor=torch.cat((s[:,:3]+rt.sensors(env).bias[:n],s[:,3:6],s[:,6:36][:,ids],s[:,36:66][:,ids],s[:,66:70]),1)
        default=env.scene['robot'].data.default_joint_pos[:n,ids]
        assert not rt.applied_action(env)[:n].any()
        errors=[]
        for i in range(n):
            raw=sensor[i].cpu().numpy()
            args=(rt.NAMES,default[i].tolist(),[],raw,float(offsets[i]))
            inputs=(raw,cmd[i].tolist(),0)
            out=Adapter(*args,gate_phase=True).observation(*inputs)
            legacy=Adapter(*args).observation(*inputs)
            assert np.array_equal(out[:-2],legacy[:-2])
            assert abs(np.linalg.norm(legacy[-2:])-1)<1e-6
            assert np.array_equal(out,legacy) if i>=8 else not out[-2:].any()
            errors.append(float(np.max(np.abs(obs[i]-out))))
        assert max(errors)<1e-6,errors
        return {'stand':max(errors[:8]),'forward005':max(errors[8:]),'phase_count':8,'width':obs.shape[1]}
    finally:
        cmd[:n]=old
        offsets[:n]=saved

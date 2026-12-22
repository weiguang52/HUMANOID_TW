from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.math import quat_apply_inverse

class ReferenceCommand(rt.AssemblyCommand):
    @property
    def command(self):
        return self._env.ref["cmd"][index(self._env)]

    def _resample_command(self,env_ids):
        pass

    def _update_command(self):
        self.vel_command_b[:] = self.command


class Split(rt.BoundedPositionAction):
    def process_actions(self,actions):
        super().process_actions(actions)
        i = (index(self._env)+1).clamp_max(LAST)
        goal = self._env.ref["q"][i,12:28] + (self._scale*actions.clamp(-1,1))[:,12:28]
        lim = self._asset.data.joint_pos_limits[:,self._joint_ids][:,12:28]
        self._processed_actions[:,12:28] = goal.clamp(lim[...,0],lim[...,1])
        self.previous[:] = self._processed_actions


class Mimic(rt.AssemblyEnv):
    def __init__(self,cfg,**kwargs):
        self.ref = {k:torch.as_tensor(wave[k],device=cfg.sim.device,dtype=torch.float32)
                    for k in ("q","v","cmd","future","hands")}
        self.start_frame = torch.zeros(cfg.scene.num_envs,device=cfg.sim.device,dtype=torch.long)
        super().__init__(cfg,**kwargs)

    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        a=self.scene["robot"]
        i=torch.randint(LAST,(len(env_ids),),device=self.device)
        if self.cfg.eval_mode:
            i.zero_()
            self._phase_offsets[env_ids]=0
        elif getattr(self,"probe",False):
            i=env_ids%(LAST+1)
        self.start_frame[env_ids]=i
        root=a.data.default_root_state[env_ids].clone()
        root[:,:3]+=self.scene.env_origins[env_ids]
        a.write_root_state_to_sim(root,env_ids=env_ids)
        ids=rt.joint_ids(self)
        q=a.data.default_joint_pos[env_ids][:,ids].clone()
        v=torch.zeros_like(q)
        if not getattr(self,"nominal_test",False):
            q[:,12:28]=self.ref["q"][i,12:28]
            v[:,12:28]=self.ref["v"][i,12:28]
        a.write_joint_state_to_sim(q,v,joint_ids=ids,env_ids=env_ids)
        self.hand_ids=[a.body_names.index(n) for n in ("left_hand","right_hand")]


def future(env):
    return env.ref["future"][index(env)]


def upper_q(env):
    err=env.scene["robot"].data.joint_pos[:,rt.joint_ids(env)][:,12:28]-env.ref["q"][index(env),12:28]
    return torch.exp(-err.square().mean(1)/.02)


def upper_v(env):
    err=env.scene["robot"].data.joint_vel[:,rt.joint_ids(env)][:,12:28]-env.ref["v"][index(env),12:28]
    return torch.exp(-err.square().mean(1)/4)


def hands(env):
    d=env.scene["robot"].data
    p=d.body_link_pos_w[:,env.hand_ids]-d.root_pos_w[:,None]
    err=quat_apply_inverse(d.root_quat_w[:,None].expand(-1,2,-1),p)-env.ref["hands"][index(env)]
    return torch.exp(-err.square().sum(2)/.0025).mean(1)


def end(env):
    return index(env)>=LAST


def configure(play=False):
    cfg=AssemblyPlayCfg() if play else AssemblyEnvCfg()
    frozen.configure(cfg)
    cfg.events.root=cfg.events.joints=cfg.events.push=None
    cfg.commands.base_velocity.class_type=ReferenceCommand
    cfg.actions.joint_positions.class_type=Split
    for g in (cfg.observations.policy,cfg.observations.critic):
        g.future=ObservationTermCfg(func=future)
    r=cfg.rewards
    r.upper_deviation=None
    r.upper_q=RewardTermCfg(func=upper_q,weight=4.)
    r.upper_v=RewardTermCfg(func=upper_v,weight=.5)
    r.hands=RewardTermCfg(func=hands,weight=2.)
    cfg.terminations.time_out=None
    # Playback loop stops exactly at LAST before another action or auto-reset.
    if not play:
        cfg.terminations.end=TerminationTermCfg(func=end)
    return cfg

gym.register(TASK,entry_point=Mimic,disable_env_checker=True)

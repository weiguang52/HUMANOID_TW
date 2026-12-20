"""Opt-in wave and kick task. Import only after Isaac Lab startup."""
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from isaaclab.managers import RewardTermCfg, TerminationTermCfg
from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import runtime as rt, v26_vel_sym_sep as frozen
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyEnvCfg, AssemblyPlayCfg

import os
CASE = os.getenv("TW_CLIP")
KICK = CASE in ("000433","kick_xy025","walk1828")
OUT = Path(__file__).resolve().parents[2]/"validation_artifacts/assembly_261110_stage2a_smoke"
if KICK:
    OUT = OUT.with_name("assembly_261110_stage2a_step2")
if CASE in ("kick_xy025","walk1828"):
    OUT = OUT.with_name("assembly_261110_stage2a_step3b")/("walk" if CASE=="walk1828" else "kick")
wave = np.load(OUT/("kick.npz" if KICK else "wave.npz"))
assert list(wave["names"]) == rt.NAMES
LAST = len(wave["q"])-1
TASK = "Unitree-TW-Assembly261110-Mimic"

def index(env):
    return (env.start_frame + env.episode_length_buf).clamp_max(LAST)

def targets(env):
    return env.ref["target"][index(env)]

class Residual(rt.BoundedPositionAction):
    def process_actions(self, actions):
        self._raw_actions[:] = actions
        i = (index(self._env)+1).clamp_max(LAST)
        goal = self._env.ref["q"][i] + self._scale*actions.clamp(-1,1)
        lim = self._asset.data.joint_pos_limits[:,self._joint_ids]
        self._processed_actions[:] = goal.clamp(lim[...,0],lim[...,1])
        self.previous[:] = self._processed_actions

class Mimic(rt.AssemblyEnv):
    def __init__(self,cfg,**kwargs):
        self.ref = {k:torch.tensor(wave[k],device=cfg.sim.device,dtype=torch.float32)
                    for k in ("q","v","root","keys","target")}
        self.start_frame = torch.zeros(cfg.scene.num_envs,dtype=torch.long,device=cfg.sim.device)
        super().__init__(cfg,**kwargs)

    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        a = self.scene["robot"]
        n = len(env_ids)
        if getattr(self,"nominal_test",False):
            root = a.data.default_root_state[env_ids].clone()
            root[:,:3] += self.scene.env_origins[env_ids]
            a.write_root_state_to_sim(root,env_ids=env_ids)
            a.write_joint_state_to_sim(a.data.default_joint_pos[env_ids],a.data.default_joint_vel[env_ids],env_ids=env_ids)
            return
        i = torch.randint(LAST,(n,),device=self.device)
        if self.cfg.eval_mode:
            i.zero_()
        elif getattr(self,"probe",False):
            i = env_ids % (LAST+1)
        self.start_frame[env_ids] = i
        root = self.ref["root"][i] if KICK else self.ref["root"].repeat(n,1)
        root[:,:3] += self.scene.env_origins[env_ids]
        a.write_root_state_to_sim(root,env_ids=env_ids)
        a.write_joint_state_to_sim(self.ref["q"][i],self.ref["v"][i],
                                   joint_ids=rt.joint_ids(self),env_ids=env_ids)
        if not hasattr(self,"key_ids"):
            self.key_ids = [a.body_names.index(n) for n in wave["bodies"]]

def errors(env):
    i = index(env)
    d = env.scene["robot"].data
    dp = d.root_pos_w-env.scene.env_origins-(env.ref["root"][i,:3] if KICK else env.ref["root"][:3])
    dq = d.joint_pos[:,rt.joint_ids(env)]-env.ref["q"][i]
    return i,d,dp,dq

def track(env):
    i,d,dp,dq = errors(env)
    dv = d.joint_vel[:,rt.joint_ids(env)]-env.ref["v"][i]
    key = d.body_link_pos_w[:,env.key_ids]-env.scene.env_origins[:,None]-env.ref["keys"][i]
    angle = 1-(d.root_quat_w*(env.ref["root"][i,3:7] if KICK else env.ref["root"][3:7])).sum(-1).square().clamp_max(1)
    return (5*torch.exp(-dq.square().mean(1)/.008)
            +torch.exp(-dv.square().mean(1)/4)
            +2*torch.exp(-angle/.012)
            +torch.exp(-dp[:,2].square()/.0004)
            +(.25 if CASE=="kick_xy025" else 1.)*torch.exp(-dp[:,:2].square().sum(1)/.0036)
            +3*torch.exp(-key.square().sum(2)/.0016).mean(1))

def deviation(env):
    _,_,dp,dq = errors(env)
    return (dp.norm(dim=1)>.12) | (dq.square().mean(1)>.09)

def end(env):
    return index(env)>=LAST

def configure(play=False):
    cfg = AssemblyPlayCfg() if play else AssemblyEnvCfg()
    frozen.configure(cfg)
    cfg.commands = {}
    cfg.events.root = cfg.events.joints = None
    cfg.actions.joint_positions.class_type = Residual
    for group in (cfg.observations.policy,cfg.observations.critic):
        group.commands.func = targets
        group.commands.params = {}
        group.phase = None
    r = cfg.rewards
    cfg.rewards = dict(track=RewardTermCfg(func=track,weight=1.),
                       action_rate=r.action_rate,effort=r.effort,
                       feet_too_near=RewardTermCfg(func=frozen.feet_too_near,weight=-50.,params={"min_dist":.042}))
    if not play:
        cfg.terminations.deviation = TerminationTermCfg(func=deviation)
        cfg.terminations.end = TerminationTermCfg(func=end)
    return cfg

gym.register(TASK,entry_point=Mimic,disable_env_checker=True)

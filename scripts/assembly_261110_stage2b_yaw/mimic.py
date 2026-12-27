"""Opt-in wave and kick task. Import only after Isaac Lab startup."""
from sole import sole_collision
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from isaaclab.managers import RewardTermCfg, TerminationTermCfg
from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import runtime as rt, v26_vel_sym_sep as frozen
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyEnvCfg, AssemblyPlayCfg

import os
CASE = os.getenv("TW_CLIP")
import json,hashlib
HOME=Path("validation_artifacts/assembly_261110_stage2b_step4b")
manifest=json.loads((HOME/"split.json").read_text())
clip=os.getenv("EVAL_CLIP")
OUT=HOME/(clip or "train")
OUT.mkdir(exist_ok=True)
ids=[clip] if clip else manifest["train"]
assert set(manifest["train"]).isdisjoint(manifest["test"])
parts=[]
for k in ids:
    path=HOME/k/"kick.npz"
    meta=next(m for m in manifest["motions"] if m["id"]==k)
    assert clip or meta["role"]=="train"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha256"]
    a=np.load(path)
    assert list(a["names"])==rt.NAMES
    parts.append(a)
lengths=np.array([len(a["q"]) for a in parts])
wave={k:np.concatenate([a[k] for a in parts]) for k in ("q","v","cmd","future","hands")}
LAST=len(wave["q"])-1
TASK="TW-Unified-ExBody-v0"

def index(env):
    return torch.minimum(env.start_frame+env.episode_length_buf,env.last_frame)

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils.math import quat_apply_inverse

class ReferenceCommand(rt.AssemblyCommand):
    @property
    def command(self):
        e=self._env
        return torch.where(e.mix[:,None],e.constant_cmd,e.ref["cmd"][index(e)])

    def _resample_command(self,env_ids):
        pass

    def _update_command(self):
        self.vel_command_b[:] = self.command


class Split(rt.BoundedPositionAction):
    def process_actions(self,actions):
        super().process_actions(actions)
        i = torch.minimum(index(self._env)+1,self._env.last_frame)
        goal = self._env.ref["q"][i,12:28] + (self._scale*actions.clamp(-1,1))[:,12:28]
        lim = self._asset.data.joint_pos_limits[:,self._joint_ids][:,12:28]
        self._processed_actions[:,12:28] = goal.clamp(lim[...,0],lim[...,1])
        self.previous[:] = self._processed_actions


class Mimic(rt.AssemblyEnv):
    def __init__(self,cfg,**kwargs):
        self.ref = {k:torch.as_tensor(wave[k],device=cfg.sim.device,dtype=torch.float32)
                    for k in ("q","v","cmd","future","hands")}
        self.start_frame = torch.zeros(cfg.scene.num_envs,device=cfg.sim.device,dtype=torch.long)
        self.ends=torch.as_tensor(lengths.cumsum()-1,device=cfg.sim.device)
        self.starts=torch.as_tensor(lengths.cumsum()-lengths,device=cfg.sim.device)
        self.last_frame=torch.zeros_like(self.start_frame)
        self.mix=torch.zeros_like(self.start_frame,dtype=torch.bool)
        self.constant_cmd=self.ref["cmd"].new_zeros((cfg.scene.num_envs,3))
        self.lo=self.constant_cmd.new_tensor([0.,-.05,-.40])
        self.hi=self.constant_cmd.new_tensor([.21,.05,.40])
        super().__init__(cfg,**kwargs)

    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        a=self.scene["robot"]
        c=torch.randint(len(lengths),(len(env_ids),),device=self.device)
        start=self.starts[c]
        i=start+(torch.rand(len(env_ids),device=self.device)*(self.ends[c]-start)).long()
        if self.cfg.eval_mode:
            i.zero_()
            self._phase_offsets[env_ids]=0
        elif getattr(self,"probe",False):
            i=env_ids%(LAST+1)
        self.last_frame[env_ids]=self.ends[torch.searchsorted(self.ends,i)]
        self.start_frame[env_ids]=i
        if self.cfg.eval_mode or getattr(self,"probe",False):
            self.mix[env_ids]=False
        else:
            u=torch.rand((len(env_ids),5),device=self.device)
            self.mix[env_ids]=u[:,0]<.35
            self.constant_cmd[env_ids]=(self.lo+u[:,2:]*(self.hi-self.lo))*(u[:,1:2]>=.15)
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
    return index(env)>=env.last_frame


def track_yaw_tight(env):
    target = env.command_manager.get_command("base_velocity")[:, 2]
    error = env.scene["robot"].data.root_ang_vel_b[:, 2] - target
    return torch.exp(-error.square() / 0.25**2)


def configure(play=False):
    cfg=AssemblyPlayCfg() if play else AssemblyEnvCfg()
    frozen.configure(cfg)
    cfg.events.root=cfg.events.joints=None
    if play:
        assert cfg.events.push is None
    else:
        assert cfg.events.push.interval_range_s==(8.,12.)
        assert cfg.events.push.params["velocity_range"]==dict(x=(-.04,.04),y=(-.04,.04))
    cfg.commands.base_velocity.class_type=ReferenceCommand
    cfg.actions.joint_positions.class_type=Split
    for g in (cfg.observations.policy,cfg.observations.critic):
        g.future=ObservationTermCfg(func=future)
    r=cfg.rewards
    if not play:
        assert (r.linear.weight,r.yaw.weight,r.clearance.weight)==(3.5,2.65,3.)
        r.linear.weight,r.yaw.weight,r.clearance.weight=5.,4.,5.
        r.yaw.func=track_yaw_tight
    if not play:
        assert r.feet_too_near.weight==-50 and r.feet_too_near.params["min_dist"]==.042
        r.feet_too_near.params["min_dist"]=0.042
    r.upper_deviation=None
    r.upper_q=RewardTermCfg(func=upper_q,weight=4.)
    r.upper_v=RewardTermCfg(func=upper_v,weight=.5)
    r.hands=RewardTermCfg(func=hands,weight=2.)
    cfg.terminations.time_out=None
    # Playback loop stops exactly at LAST before another action or auto-reset.
    if not play:
        cfg.terminations.end=TerminationTermCfg(func=end)
        cfg.terminations.sole_collision=TerminationTermCfg(func=sole_collision)
    return cfg

gym.register(TASK,entry_point=Mimic,disable_env_checker=True)

"""Assembly-specific control frame, sensor timing and bounded target actions."""
from pathlib import Path
import sys,json,math,types
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp.commands import UniformVelocityCommand,UniformVelocityCommandCfg
from isaaclab.envs.mdp.actions import JointPositionAction,JointPositionActionCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply,quat_mul,quat_from_euler_xyz,wrap_to_pi
ROOT=Path(__file__).resolve().parents[7]
sys.path.append(str(ROOT/'scripts/assembly_261110'))
from isaac_servo import AssemblyServo,AssemblyServoCfg
from servo_core import PhysicsDelay
CONTRACT=json.loads((Path(__file__).parent/'robot_contract.json').read_text())
NAMES=CONTRACT['nominal']['joint_names'];FEET=CONTRACT['feet']
def scale_for(n):
 if n in ('Lfoot_joint','Rfoot_joint'):return .10
 if 'knee_pitch' in n:return .25
 if 'hip_pitch' in n:return .20
 if 'ankle_pitch' in n:return .15
 if n.startswith(('neck','waist')):return .05
 if n.startswith(('left_hip','right_hip','left_ankle','right_ankle')):return .10
 return .08
SCALES={n:scale_for(n) for n in NAMES}
def canonical(v):return torch.stack((v[...,1],-v[...,0],v[...,2]),dim=-1)
def heading_from_quat(q):
 forward=torch.zeros(q.shape[:-1]+(3,),device=q.device);forward[...,1]=1
 f=quat_apply(q,forward);return torch.atan2(f[...,1],f[...,0])
class TrainingServo(AssemblyServo):
 def __init__(self,cfg,*args,**kwargs):
  super().__init__(cfg,*args,**kwargs);self._tick=0
  self._tick_delay=PhysicsDelay(.010,cfg.physics_dt,self._num_envs,1,device=self._device,dtype=torch.float64)
  self.applied_position_target=torch.zeros_like(self.applied_effort)
  self.applied_command_age_ms=torch.zeros(self._num_envs,device=self._device)
 def reset(self,env_ids=None):
  super().reset(env_ids)
  if hasattr(self,'_tick_delay'):self._tick_delay.reset(env_ids)
 def compute(self,action,joint_pos,joint_vel):
  result=super().compute(action,joint_pos,joint_vel)
  self.applied_position_target=self._command_delay.history[self._command_delay.cursor].clone()
  tick=torch.full((self._num_envs,1),self._tick,device=self._device,dtype=torch.float64)
  delayed=self._tick_delay.push(tick,initial=tick)
  self.applied_command_age_ms=(tick[:,0]-delayed[:,0])*self.cfg.physics_dt*1000
  self._tick+=1
  return result
@configclass
class TrainingServoCfg(AssemblyServoCfg):
 class_type:type=TrainingServo
class DelayedSensors:
 def __init__(self,env):
  self.env=env;self.asset=env.scene['robot'];self.last_tick=-1
  self.state=PhysicsDelay(.005,env.physics_dt,env.num_envs,70,device=env.device)
  self.time=PhysicsDelay(.005,env.physics_dt,env.num_envs,1,device=env.device,dtype=torch.float64)
  self.latest=torch.zeros((env.num_envs,70),device=env.device)
  self.stamp=torch.zeros((env.num_envs,1),device=env.device,dtype=torch.float64)
  self.bias=torch.zeros((env.num_envs,3),device=env.device)
 def raw(self):
  d=self.asset.data
  return torch.cat((d.root_ang_vel_b,d.projected_gravity_b,d.joint_pos,d.joint_vel,d.root_quat_w),dim=-1)
 def initialize(self):
  missing=~self.state.valid
  if missing.any():
   raw=self.raw();tick=float(getattr(self.env,'_sim_step_counter',0))
   self.state.history[:,missing]=raw[missing];self.state.valid[missing]=True
   self.time.history[:,missing]=tick;self.time.valid[missing]=True
   self.latest[missing]=raw[missing];self.stamp[missing]=tick
 def reset(self,ids):
  self.state.reset(ids);self.time.reset(ids)
  span=0. if getattr(self.env.cfg,'eval_mode',False) else .01
  self.bias[ids]=torch.empty((len(ids),3),device=self.env.device).uniform_(-span,span)
 def capture(self):
  tick=getattr(self.env,'_sim_step_counter',0)
  if tick==self.last_tick:return
  self.initialize();raw=self.raw()
  times=torch.full((self.env.num_envs,1),tick,device=self.env.device,dtype=torch.float64)
  self.latest=self.state.push(raw,initial=raw);self.stamp=self.time.push(times,initial=times);self.last_tick=tick
 def read(self):
  self.initialize();return self.latest
def sensors(env):
 if not hasattr(env,'_assembly_sensors'):env._assembly_sensors=DelayedSensors(env)
 return env._assembly_sensors
def joint_ids(env):
 if not hasattr(env,'_assembly_joint_ids'):
  ids,n=env.scene['robot'].find_joints(NAMES,preserve_order=True);assert n==NAMES
  env._assembly_joint_ids=ids
 return env._assembly_joint_ids
def sensed_gyro(env):return canonical(sensors(env).read()[:,:3]+sensors(env).bias)
def sensed_gravity(env):return canonical(sensors(env).read()[:,3:6])
def sensed_q(env):return sensors(env).read()[:,6:36][:,joint_ids(env)]-env.scene['robot'].data.default_joint_pos[:,joint_ids(env)]
def sensed_qd(env):return sensors(env).read()[:,36:66][:,joint_ids(env)]
def true_velocity(env):
 a=env.scene['robot'].data;yaw=heading_from_quat(a.root_quat_w);v=a.root_lin_vel_w
 return torch.stack((torch.cos(yaw)*v[:,0]+torch.sin(yaw)*v[:,1],-torch.sin(yaw)*v[:,0]+torch.cos(yaw)*v[:,1],v[:,2]),dim=-1)
def true_gyro(env):return canonical(env.scene['robot'].data.root_ang_vel_b)
def true_gravity(env):return canonical(env.scene['robot'].data.projected_gravity_b)
def true_q(env):return env.scene['robot'].data.joint_pos[:,joint_ids(env)]-env.scene['robot'].data.default_joint_pos[:,joint_ids(env)]
def true_qd(env):return env.scene['robot'].data.joint_vel[:,joint_ids(env)]
def applied_action(env):
 a=env.scene['robot'];act=a.actuators['servo'];ids=joint_ids(env)
 ordered=[act.joint_names.index(n) for n in NAMES]
 scale=torch.tensor([SCALES[n] for n in NAMES],device=env.device)
 out=(act.applied_position_target[:,ordered]-a.data.default_joint_pos[:,ids])/scale
 return torch.where(act._command_delay.valid[:,None],out,torch.zeros_like(out))
def phase(env):
 if not hasattr(env,'_phase_offsets'):env._phase_offsets=torch.zeros(env.num_envs,device=env.device)
 p=(env.episode_length_buf*env.step_dt/.4+env._phase_offsets)%1.
 return torch.stack((torch.sin(2*math.pi*p),torch.cos(2*math.pi*p)),dim=-1)
class AssemblyCommand(UniformVelocityCommand):
 def _resample_command(self,env_ids):
  super()._resample_command(env_ids)
  self.heading_target[env_ids]=heading_from_quat(self.robot.data.root_quat_w[env_ids])+torch.empty(len(env_ids),device=self.device).uniform_(-.5,.5)
 def _update_command(self):
  ids=self.is_heading_env.nonzero(as_tuple=False).flatten()
  q=sensors(self._env).read()[:,66:70]
  error=wrap_to_pi(self.heading_target[ids]-heading_from_quat(q[ids]))
  self.vel_command_b[ids,2]=torch.clamp(self.cfg.heading_control_stiffness*error,*self.cfg.ranges.ang_vel_z)
  self.vel_command_b[self.is_standing_env]=0
 def _update_metrics(self):
  steps=self.cfg.resampling_time_range[1]/self._env.step_dt
  self.metrics['error_vel_xy']+=torch.linalg.vector_norm(self.vel_command_b[:,:2]-true_velocity(self._env)[:,:2],dim=-1)/steps
  self.metrics['error_vel_yaw']+=torch.abs(self.vel_command_b[:,2]-self.robot.data.root_ang_vel_b[:,2])/steps
@configclass
class AssemblyCommandCfg(UniformVelocityCommandCfg):
 class_type:type=AssemblyCommand
class BoundedPositionAction(JointPositionAction):
 @property
 def joint_names(self):return self._joint_names
 def __init__(self,cfg,env):
  super().__init__(cfg,env);self.previous=self._asset.data.default_joint_pos[:,self._joint_ids].clone()
 def process_actions(self,actions):
  super().process_actions(torch.clamp(actions,-1,1))
  limit=self._asset.data.joint_pos_limits[:,self._joint_ids]
  requested=torch.maximum(torch.minimum(self._processed_actions,limit[:,:,1]),limit[:,:,0])
  delta=3.*self._env.step_dt
  self._processed_actions[:]=torch.maximum(torch.minimum(requested,self.previous+delta),self.previous-delta)
  self.previous[:]=self._processed_actions
 def reset(self,env_ids=None):
  super().reset(env_ids)
  if hasattr(self,'previous'):self.previous[env_ids]=self._asset.data.default_joint_pos[env_ids][:,self._joint_ids] if env_ids is not None else self._asset.data.default_joint_pos[:,self._joint_ids]
@configclass
class BoundedPositionActionCfg(JointPositionActionCfg):
 class_type:type=BoundedPositionAction
def reset_root(env,env_ids):
 a=env.scene['robot'];root=a.data.default_root_state[env_ids].clone();root[:,:3]+=env.scene.env_origins[env_ids]
 yaw=torch.empty(len(env_ids),device=env.device).uniform_(-math.pi,math.pi)
 if getattr(env.cfg,'eval_mode',False):yaw.zero_()
 zero=torch.zeros_like(yaw);root[:,3:7]=quat_mul(quat_from_euler_xyz(zero,zero,yaw),root[:,3:7])
 root[:,7:]=0;a.write_root_state_to_sim(root,env_ids=env_ids)
class AssemblyEnv(ManagerBasedRLEnv):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self._scene_update_original=self.scene.update;self.scene.update=self._scene_update_with_sensing
  self._monitor_step=0;self._monitor_file=None
 def _scene_update_with_sensing(self,dt):
  self._scene_update_original(dt);sensors(self).capture()
 def _reset_idx(self,env_ids):
  super()._reset_idx(env_ids)
  if hasattr(self,'_assembly_sensors'):self._assembly_sensors.reset(env_ids)
  if not hasattr(self,'_phase_offsets'):self._phase_offsets=torch.zeros(self.num_envs,device=self.device)
  self._phase_offsets[env_ids]=torch.rand(len(env_ids),device=self.device)
 def step(self,action):
  result=super().step(action);self._monitor_step+=1
  if self._monitor_step%24==0:
   from .rewards import foot_ids
   robot=self.scene['robot'];act=robot.actuators['servo'];sense=sensors(self)
   age=(self._sim_step_counter-sense.stamp[:,0])*self.physics_dt*1000
   forces=self.scene['contact_forces'].data.net_forces_w[:,foot_ids(self)[1],2]
   row={'control_step':self._monitor_step,'physics_tick':self._sim_step_counter,'command_delay_ms_max':float(act.applied_command_age_ms.max()),'sensor_delay_ms_max':float(age.max()),'max_torque_Nm':float(act.applied_effort.abs().max()),'max_normalized_torque':float((act.applied_effort.abs()/act._stall).max()),'mean_terminal_foot_Fz_N':forces.mean(0).tolist(),'finite_state':bool(torch.isfinite(robot.data.joint_pos).all()),'finite_action':bool(torch.isfinite(action).all()),'finite_reward':bool(torch.isfinite(result[1]).all()),'finite_observation':bool(torch.isfinite(result[0]['policy']).all()),'mean_episode_steps':float(self.episode_length_buf.float().mean())}
   path=getattr(self.cfg,'audit_path','')
   if path:
    with open(path,'a') as f:f.write(json.dumps(row)+'\n')
   if not all(row[x] for x in ['finite_state','finite_action','finite_reward','finite_observation']):raise RuntimeError('Nonfinite Assembly task state/action')
  return result

"""Opt-in TBC DC-servo adapter. Requires Isaac Sim5+ effort-based joint friction."""
from isaaclab.actuators import IdealPDActuator,IdealPDActuatorCfg
from isaaclab.utils import configclass
import torch
from servo_core import servo_torque,stall_torques,PhysicsDelay
class AssemblyServo(IdealPDActuator):
 def __init__(self,cfg,*args,**kwargs):
  names=kwargs.get('joint_names',args[0] if args else None)
  super().__init__(cfg,*args,**kwargs)
  self._stall=stall_torques(names,device=self._device,dtype=self.computed_effort.dtype)
  self._command_delay=PhysicsDelay(.010,cfg.physics_dt,self._num_envs,self.num_joints,device=self._device,dtype=self.computed_effort.dtype)
 def reset(self,env_ids=None):self._command_delay.reset(env_ids)
 def compute(self,control_action,joint_pos,joint_vel):
  if control_action.joint_positions is None:raise ValueError('Position command required')
  if control_action.joint_efforts is not None and torch.any(control_action.joint_efforts!=0):raise ValueError('TBC servo does not accept additional torque feedforward')
  q=self._command_delay.push(control_action.joint_positions,initial=joint_pos)
  self.computed_effort=servo_torque(q,joint_pos,joint_vel,self._stall)
  self.applied_effort=self.computed_effort.clone()
  control_action.joint_positions=None;control_action.joint_velocities=None;control_action.joint_efforts=self.applied_effort
  return control_action
@configclass
class AssemblyServoCfg(IdealPDActuatorCfg):
 class_type:type=AssemblyServo
 physics_dt:float=.001
 stiffness=0.
 damping=0.
 armature=2e-4
 friction=.01
 dynamic_friction=.01
 viscous_friction=.002
 effort_limit=.6
 effort_limit_sim=.6
 velocity_limit_sim=100.

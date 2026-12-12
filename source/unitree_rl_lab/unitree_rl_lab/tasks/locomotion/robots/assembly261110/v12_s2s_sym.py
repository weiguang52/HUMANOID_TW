"""Issue23 v12: symmetry, broad forward basin, training-only robustness."""
import math,torch
from isaaclab.envs import mdp
from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
from . import runtime as rt
from .yaw_weight_v11 import configure as v11_configure
class V12Servo(rt.TrainingServo):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.kp_scale=torch.empty_like(self.applied_effort).uniform_(.9,1.1)
 def compute(self,action,joint_pos,joint_vel):
  result=super().compute(action,joint_pos,joint_vel)
  duty=torch.clamp(self.kp_scale*(self.applied_position_target-joint_pos)/math.radians(4.),-1.,1.)
  raw=self._stall*(duty-joint_vel/6.5)
  self.computed_effort=torch.maximum(torch.minimum(raw,self._stall),-self._stall)
  self.applied_effort=self.computed_effort.clone();result.joint_efforts=self.applied_effort
  return result
@configclass
class V12ServoCfg(rt.TrainingServoCfg):
 class_type:type=V12Servo
def track_linear(env):
 c=env.command_manager.get_command('base_velocity');e=rt.true_velocity(env)[:,:2]-c[:,:2]
 return .5*(.75*torch.exp(-(e[:,0]/.08).square())+.25*torch.exp(-(e[:,0]/.25).square()))+.5*torch.exp(-(e[:,1]/.04).square())
def initialize_reset_velocity_limits(env,env_ids):
 # Isaac initializes this derived buffer to zero until the first actuator update.
 # Populate it from the existing actuator limits before the first offset reset.
 asset=env.scene['robot']
 for actuator in asset.actuators.values():
  asset.data.soft_joint_vel_limits[:,actuator.joint_indices]=actuator.velocity_limit
def configure(cfg):
 v11_configure(cfg);cfg.rewards.linear.func=track_linear
 if getattr(cfg,'eval_mode',False):return
 cfg.events.v12_reset_velocity_limits=EventTermCfg(func=initialize_reset_velocity_limits,mode='startup')
 cfg.events.joints.func=mdp.reset_joints_by_offset
 cfg.events.joints.params={'position_range':(-.03,.03),'velocity_range':(-.1,.1)}
 cfg.events.push.interval_range_s=(3.,6.)
 cfg.events.push.params={'velocity_range':{'x':(-.08,.08),'y':(-.08,.08),'roll':(-.15,.15),'pitch':(-.15,.15)}}
 cfg.events.material.params['static_friction_range']=(.55,1.15)
 cfg.events.material.params['dynamic_friction_range']=(.45,1.05)
 cfg.scene.robot.actuators['servo']=V12ServoCfg(joint_names_expr=['.*'])
def configure_agent(agent):
 agent.algorithm.symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=True,use_mirror_loss=True,mirror_loss_coeff=.1,data_augmentation_func='unitree_rl_lab.tasks.locomotion.robots.assembly261110.symmetry_v12:data_augmentation')

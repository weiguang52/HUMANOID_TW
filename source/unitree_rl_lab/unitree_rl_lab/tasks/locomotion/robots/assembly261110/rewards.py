"""Rewards in the forward +Y / left -X native-body control frame."""
import math,torch
from isaaclab.utils.math import quat_apply
from .runtime import FEET,CONTRACT,true_velocity
def foot_ids(env):
 if not hasattr(env,'_assembly_foot_ids'):
  a,n=env.scene['robot'].find_bodies(FEET,preserve_order=True);b,m=env.scene['contact_forces'].find_bodies(FEET,preserve_order=True)
  assert n==FEET and m==FEET;env._assembly_foot_ids=(a,b)
 return env._assembly_foot_ids
def moving(env, linear_threshold=None):
 if linear_threshold is None:linear_threshold=getattr(getattr(env,"cfg",None),"moving_linear_threshold",.025)
 c=env.command_manager.get_command('base_velocity');return (torch.linalg.vector_norm(c[:,:2],dim=1)>linear_threshold)|(c[:,2].abs()>.1)
def track_linear(env):
 c=env.command_manager.get_command('base_velocity');return torch.exp(-torch.sum((true_velocity(env)[:,:2]-c[:,:2])**2,dim=1)/.08**2)
def track_yaw(env):
 c=env.command_manager.get_command('base_velocity');return torch.exp(-(env.scene['robot'].data.root_ang_vel_b[:,2]-c[:,2])**2/.4**2)
def gait_state(env):
 if not hasattr(env,'_phase_offsets'):env._phase_offsets=torch.zeros(env.num_envs,device=env.device)
 p=(env.episode_length_buf*env.step_dt/.4+env._phase_offsets)%1
 return torch.stack((p,(p+.5)%1),dim=1)
def gait_contact(env):
 contact=env.scene['contact_forces'].data.net_forces_w[:,foot_ids(env)[1],2]>.3
 desired=gait_state(env)>=.45
 return (contact==desired).float().mean(1)*moving(env)
def sole_heights(env):
 d=env.scene['robot'].data;ids=foot_ids(env)[0];pos=d.body_link_pos_w[:,ids];q=d.body_link_quat_w[:,ids]
 if not hasattr(env,'_sole_points'):env._sole_points=torch.tensor(CONTRACT['corners'],device=env.device,dtype=pos.dtype)
 points=env._sole_points[None].expand(env.num_envs,-1,-1,-1)
 world=quat_apply(q[:,:,None,:].expand(-1,-1,8,-1).reshape(-1,4),points.reshape(-1,3)).reshape(env.num_envs,2,8,3)+pos[:,:,None,:]
 return world[:,:,:,2].amin(2)
def clearance(env):
 p=gait_state(env);swing=p<.45;target=.02*torch.sin(math.pi*torch.clamp(p/.45,0,1))
 score=torch.exp(-((sole_heights(env)-target)/.015)**2)*swing
 return score.sum(1)/swing.sum(1).clamp(min=1)*moving(env)
def foot_flat(env):
 ids=foot_ids(env)[0];q=env.scene['robot'].data.body_link_quat_w[:,ids]
 corners=torch.tensor(CONTRACT['corners'],device=env.device,dtype=q.dtype)
 normals=corners[:,1]-corners[:,0];normals=normals/torch.linalg.vector_norm(normals,dim=1,keepdim=True)
 normals=normals[None].expand(env.num_envs,-1,-1)
 up=quat_apply(q.reshape(-1,4),normals.reshape(-1,3)).reshape(env.num_envs,2,3)[:,:,2]
 stance=(env.scene['contact_forces'].data.net_forces_w[:,foot_ids(env)[1],2]>.3).float()
 return ((1-up).square()*stance).sum(1)
def effort_fraction(env):
 a=env.scene['robot'].actuators['servo'];return (a.applied_effort/a._stall).square().mean(1)

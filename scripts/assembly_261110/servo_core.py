"""TBC-equivalent DC servo and deterministic physics-tick delays; no simulator import."""
import math
import torch
UPPER_PREFIX=("waist","neck","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist")
PHYSICS_DT=.001
COMMAND_DELAY=.010
SENSE_DELAY=.005
ARMATURE=2e-4
COULOMB_FRICTION=.01
VISCOUS_FRICTION=.002
def stall_torques(names, *, device=None, dtype=torch.float32):
 return torch.tensor([.3 if n.startswith(UPPER_PREFIX) else .6 for n in names],device=device,dtype=dtype)
def servo_torque(target,position,velocity,stall):
 duty=torch.clamp((target-position)/math.radians(4.),-1.,1.)
 raw=stall*(duty-velocity/6.5)
 return torch.maximum(torch.minimum(raw,stall),-stall)
class PhysicsDelay:
 """Push once per physics tick, never per policy tick. Reset prehistory from measured initial state."""
 def __init__(self,seconds,dt,num_envs,num_features,*,device=None,dtype=torch.float32):
  if not math.isfinite(dt) or dt<=0 or not math.isfinite(seconds) or seconds<0:raise ValueError("Invalid delay")
  steps=round(seconds/dt)
  if abs(steps*dt-seconds)>1e-10:raise ValueError("Delay must be an integer physics timestep")
  self.steps=steps;self.cursor=0
  self.history=torch.zeros((steps+1,num_envs,num_features),device=device,dtype=dtype)
  self.valid=torch.zeros(num_envs,device=device,dtype=torch.bool)
 def reset(self,env_ids=None):
  if env_ids is None:self.valid[:]=False
  else:self.valid[env_ids]=False
 def push(self,value,*,initial=None):
  if value.shape!=self.history.shape[1:]:raise ValueError("Delay shape changed")
  initial=value if initial is None else initial
  if initial.shape!=value.shape:raise ValueError("Initial delay shape changed")
  missing=~self.valid
  self.history[:,missing]=initial[missing]
  self.valid[missing]=True
  self.history[self.cursor]=value
  out=self.history[(self.cursor+1)%len(self.history)].clone()
  self.cursor=(self.cursor+1)%len(self.history)
  return out

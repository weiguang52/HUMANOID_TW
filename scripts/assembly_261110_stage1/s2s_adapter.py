"""Pure NumPy deployment adapter; contract ordered joints, physics-tick delays."""
import numpy as np
from collections import deque
class Delay:
 def __init__(self,n,initial):
  self.buf=deque([np.array(initial,copy=True) for _ in range(n+1)],maxlen=n+1)
 def push(self,x):
  self.buf.append(np.array(x,copy=True));return self.buf[0].copy()
def canonical(v):
 return np.asarray(v)[[1,0,2]]*np.array([1,-1,1])
def rotation(q):
 w,x,y,z=q
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def heading(q):
 f=rotation(q)[:,1];return np.arctan2(f[1],f[0])
def scales(names):
 return np.array([.10 if n in ('Lfoot_joint','Rfoot_joint') else .25 if 'knee_pitch' in n else .20 if 'hip_pitch' in n else .15 if 'ankle_pitch' in n else .05 if n.startswith(('neck','waist')) else .10 if n.startswith(('left_hip','right_hip','left_ankle','right_ankle')) else .08 for n in names])
class Adapter:
 def __init__(self,names,default,limits,initial_sensor,phase=0.,gate_phase=False):
  self.gate_phase=gate_phase
  self.default=np.array(default);self.scale=scales(names);self.limits=np.array(limits)
  self.previous=self.default.copy();self.command=Delay(10,self.default);self.sensor=Delay(5,initial_sensor)
  self.applied=self.default.copy();self.phase=phase
 def action(self,a):
  target=np.clip(self.default+np.clip(a,-1,1)*self.scale,self.limits[:,0],self.limits[:,1])
  self.previous=np.clip(target,self.previous-.06,self.previous+.06)
  return self.previous.copy()
 def observation(self,sensor,command,step):
  # sensor canonical contract order: native gyro/gravity,q,qd,wxyz.
  p=(step*.02/.4+self.phase)%1.
  clock=np.array([np.sin(2*np.pi*p),np.cos(2*np.pi*p)])
  if self.gate_phase:
   c=np.asarray(command,dtype=np.float32)
   if not (np.linalg.norm(c[:2])>np.float32(.025) or abs(c[2])>np.float32(.1)):clock[:]=0
  return np.concatenate([canonical(sensor[:3])*.2,canonical(sensor[3:6]),command,sensor[6:36]-self.default,sensor[36:66]*.05,(self.applied-self.default)/self.scale,clock]).astype(np.float32)

from v20_phase_diagnosis import *
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation as R
def rot(q):return R.from_quat(np.roll(q,-1))
def trace(job):
 v,i,k,h=job
 _,m,d,*rest=setup(v,h)()
 name=b.CASES[i][0]
 z=np.load(B/f'{v}_{i}_{k}_{h}'/(name+'.npz'))
 feet=[m.geom(n+'_sole_box').id for n in ('left','right')]
 chest=m.body('chest').id
 r0=rot(d.xquat[chest])
 data=[]
 q=z['qpos'];tau=z['tau']
 for t,u in enumerate(tau[:2001]):
  d.qfrc_applied[rest[1]]=u
  mj.mj_step(m,d)
  assert abs(q[t]-d.qpos).max()<1e-8
  F=np.zeros(2)
  for j,c in enumerate(d.contact):
   if m.geom('floor').id not in c.geom:continue
   for l,g in enumerate(feet):
    if g in c.geom:
     f=np.zeros(6);mj.mj_contactForce(m,d,j,f)
     F[l]+=(c.frame.reshape(3,3).T@f[:3])[2]*(1 if c.geom[1]==g else -1)
  heights=[1000*(d.geom_xpos[g,2]-abs(d.geom_xmat[g,6:])@m.geom_size[g]) for g in feet]
  root=(rot(d.xquat[m.body('base_link').id])*R.from_euler('z',90,degrees=True)).as_euler('xyz',degrees=True)
  torso=(rot(d.xquat[chest])*r0.inv()).as_euler('xyz',degrees=True)
  data.append(np.r_[t,F,heights,root,torso])
 a=np.array(data)
 np.savetxt(O/f'v{v}_{name}_{k}of8.csv',a,delimiter=',',fmt='%.7g',header='ms,FzL_N,FzR_N,hL_mm,hR_mm,baseRoll,basePitch,baseYaw,chestRoll,chestPitch,chestYaw')
 side=None;events=[]
 for t in range(len(a)-19):
  x=a[t:t+20,1]-a[t:t+20,2]
  y='L' if min(x)>1 else 'R' if max(x)<-1 else None
  if y and y!=side:events.append((t,y));side=y
 print(v,i,k,events[:3],np.round(abs(a[:501,5:8]).max(0),2),np.round(a[:501,3:5].max(0),2),np.round(a[[200,500,800,1000],5],2))
for job in paired:trace(job)

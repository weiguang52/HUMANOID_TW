import sys,json,hashlib
import numpy as np
import mujoco as mj
from derive import OUT,m,d,geometry,separation
from travel import reconstruct,runs
sys.path.insert(0,"scripts/assembly_261110")
from native_resampling import resample
from motion_contract import map_native
C=OUT.with_name("assembly_261110_stage2b_step1")
names=np.load(OUT/"kick.npz")["names"].tolist()
qa=[m.joint(n).qposadr[0] for n in names]
vi=[m.joint(n).dofadr[0] for n in names]
def test(path,rate):
 k=path.stem
 raw=np.load(C/"raw"/path.name)
 t=np.arange(len(raw))/90
 tt=np.arange(int(t[-1]*50)+1)/50
 q0=map_native(resample(raw,t,tt),names[:28])
 sample=np.minimum(np.arange(int(np.ceil(tt[-1]/(.02*rate)))+1)*.02*rate,tt[-1])
 q=np.stack([np.interp(sample,tt,c) for c in q0.T],1)
 v=np.gradient(q,.02,axis=0)
 if abs(v).max()>=6.5:return dict(speed=float(abs(v).max()),passed=False)
 root=np.tile([0.,0.,.297,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.],(len(q),1))
 local=[]
 for x in q:
    d.qpos[:7]=root[0,:7]
    d.qpos[qa]=x
    mj.mj_forward(m,d)
    local.append(geometry())
 local=np.array(local)
 sat=np.array(list(map(separation,local)))
 lat=np.diff(local.mean(2)[:,:,0],axis=1).min()*1000
 src=dict(source_path=str(path),source_fps=20,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 reconstruct(root,local,sample,None,m,d,qa,q,C,rate,src)
 info=np.load(C/f"support{rate}.npz")
 s=info["support"]
 vel=np.zeros((len(q),m.nv));vel[:,:6]=root[:,7:];vel[:,vi]=v
 acc=np.gradient(vel,.02,axis=0)
 tau=[];xyz=[]
 for i,x in enumerate(q):
    d.qpos[:7]=root[i,:7];d.qpos[qa]=x;d.qvel[:]=vel[i]
    mj.mj_forward(m,d);xyz.append(geometry())
    d.qacc[:]=acc[i];f=np.zeros(m.nv);mj.mj_rne(m,d,1,f)
    tau.append(abs((f+m.dof_armature*acc[i])[vi]))
 tau=np.array(tau);xyz=np.array(xyz)
 z=xyz[...,2].min(2)*1000
 leg=tau[:,np.r_[0:12,28:30]].max();upper=tau[:,12:28].max()
 center=xyz.mean(2)[:,:,:2]
 slip=max(np.linalg.norm(center[l:r,j]-center[l,j],axis=1).max()*1000 for j in (0,1) for l,r in runs(s==j))
 error=np.linalg.norm(root[:,:2]-info["prior"],axis=1)*1000
 passed=bool(lat>33 and sat.min()>=0 and leg<.6 and upper<.3 and z.min()>-2 and z.min(1).max()<2 and slip<2 and len(set(s))==2)
 if abs(v).max()<6.5:np.savez_compressed(C/f"{k}_{rate}.npz",root=root,q=q,support=s,xyz=xyz)
 return dict(speed=abs(v).max(),passed=passed,leg=leg,upper=upper,lat=lat,overlap=int((sat<0).sum()),slip=slip,prior_max=error.max(),prior_mean=error.mean(),zmin=z.min(),zmax=z.min(1).max(),switches=int((np.diff(s)!=0).sum()),sha=src["sha256"])
if __name__=="__main__":
 from pathlib import Path
 for line in (C/"list").read_text().splitlines():
    p=Path(line)
    if not (C/"raw"/p.name).exists():continue
    for speed in (.7,.8,.9,1.):
        try:r=test(p,speed)
        except ValueError as e:print(p.stem,str(e),file=sys.stderr);break
        print(json.dumps(dict(id=p.stem,rate=speed,**r)),flush=True)
        if not r["passed"]:break

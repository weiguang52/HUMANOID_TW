import numpy as np,json
import walk as w
a=np.load(w.C.with_name("assembly_261110_stage2a_smoke")/"wave.npz")
q,v,r=a["q"],a["v"],a["root"]
assert np.array_equal(a["names"],w.names)
assert all(np.isfinite(a[k]).all() for k in ("q","v","root","target","keys"))
assert not r[7:].any()
tau=[];sat=[];gap=[]
for x,y,z in zip(q,v,np.gradient(v,.02,axis=0)):
    d,m=w.d,w.m
    d.qpos[:7]=r[:7];d.qpos[w.qa]=x;d.qvel[w.vi]=y
    w.mj.mj_forward(m,d)
    g=w.geometry();sat.append(w.separation(g));gap.append(g[...,2].min()*1000)
    d.qacc[:]=0;d.qacc[w.vi]=z
    f=np.zeros(m.nv);w.mj.mj_rne(m,d,1,f)
    tau.append(abs((f+m.dof_armature*d.qacc)[w.vi]))
t=np.array(tau)
print(json.dumps(dict(id="000113",n=len(q),speed=float(abs(v).max()),zmin=min(gap),zmax=max(gap),overlap=int((np.array(sat)<0).sum()),leg=t[:,np.r_[0:12,28:30]].max(),upper=t[:,12:28].max(),lo=[0]*4,hi=[0]*4,clean=bool(min(sat)>=0 and min(gap)>=0 and max(gap)<2 and abs(v).max()<6))))

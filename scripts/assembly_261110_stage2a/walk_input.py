from derive import OUT,m,d,geometry,bodies
import numpy as np
x=np.load(OUT.with_name("assembly_261110_stage2a_step3a")/"001828_0.7.npz")
q,root=x["q"],x["root"]
names=np.load(OUT/"kick.npz")["names"]
idx=[m.joint(n).qposadr[0] for n in names]
keys=[]
assert len(q)==347
for i,row in enumerate(root):
    d.qpos[:7]=row[:7]
    d.qpos[idx]=q[i]
    from mujoco import mj_forward
    mj_forward(m,d)
    assert np.allclose(geometry(),x["xyz"][i]) and geometry()[...,2].min()>0
    keys.append([d.body(b).xpos.copy() for b in bodies])
v=np.gradient(q,.02,axis=0)
target=np.concatenate([q[np.minimum(np.arange(len(q))+i,len(q)-1)] for i in (0,2,5,10)]
                      +[root[:,[3,4,5,6,2]]],1)
assert all(np.isfinite(r).all() for r in (q,v,keys,target,root))
np.savez(OUT.with_name("assembly_261110_stage2a_step3b")/"walk/kick.npz",q=q,v=v,keys=keys,
         target=target,root=root,names=names,bodies=bodies,xyz=x["xyz"])

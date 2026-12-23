"""Freeze a source-disjoint split and precompute commands before training."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
import walk as w
from derive import geometry,bodies
h=w.C
train=sys.argv[1].split(',')
test=sys.argv[2].split(',')
assert 8<=len(train)<=10 and 2<=len(test)<=3
assert train[:4]==["000113","001828","008293","005112"]
assert len(set(train+test))==len(train+test) and not (h/"split.json").exists()
records={x["id"]:x for f in ("full.jsonl","extra.jsonl","turnextra.jsonl","wave.json") for x in map(json.loads,open(h/f))}
hashes=set()
motions=[]
for k in train+test:
    row=records[k]
    assert row["clean"] and row["n"]<=901 and row["speed"]<(6 if k=="000113" else 4.5)
    if k=="000113":
        x=np.load(h.with_name("assembly_261110_stage2a_smoke")/"wave.npz")
        r=np.tile(x["root"],(len(x["q"]),1))
    else:
        assert row["sha"] not in hashes
        hashes.add(row["sha"])
        x=np.load(h/(k+"_0.45.npz"))
        r=x["root"]
    q=x["q"]; n=len(q)
    assert n==row["n"]
    xyz=[];keys=[]
    for i in range(n):
        w.d.qpos[:7]=r[i,:7];w.d.qpos[w.qa]=q[i]
        w.mj.mj_forward(w.m,w.d)
        xyz.append(geometry())
        keys.append([w.d.body(b).xpos.copy() for b in bodies])
    xyz=np.array(xyz)
    assert xyz[...,2].min()>=0 and xyz[...,2].min((1,2)).max()<.002
    assert min(map(w.separation,xyz))>=0
    rot=Rotation.from_quat(r[:,[4,5,6,3]]).inv()
    v=rot.apply(r[:,7:10])
    cmd=np.column_stack((v[:,1],-v[:,0],rot.apply(r[:,10:])[:,2]))
    target=np.concatenate([q[np.minimum(np.arange(n)+i,n-1)] for i in (0,2,5,10)],1)
    a=dict(q=q,v=np.gradient(q,.02,axis=0),root=r,keys=np.array(keys),xyz=xyz,cmd=cmd,target=target,
           future=target.reshape(n,4,30)[:,:,12:28].reshape(n,64),
           hands=np.einsum("nij,nkj->nki",rot.as_matrix(),np.array(keys)[:,-2:]-r[:,None,:3]))
    assert all(np.isfinite(z).all() for z in a.values())
    assert cmd[:,0].max()<=.21 and abs(cmd[:,2]).max()<=.45
    out=h/k;out.mkdir(exist_ok=True)
    np.savez(out/"kick.npz",**a,names=w.names,bodies=bodies)
    motions.append(dict(id=k,role="train" if k in train else "test",frames=n,metrics=row,
        sha256=hashlib.sha256((out/"kick.npz").read_bytes()).hexdigest()))
with (h/"split.json").open("x") as f:
    json.dump(dict(motions=motions,train=train,test=test,target_fps=50),f,indent=2)

"""CPU-only, coordinate-preserving support reconstruction and feasibility tests."""
from pathlib import Path
import json
import itertools
import numpy as np
import mujoco as mj

V = Path("validation_artifacts")
OUT = V/"assembly_261110_stage2a_step2"
M = V/"assembly_261110_stage0/motions50"
m = mj.MjModel.from_xml_path(str(V/"assembly_261110_v20_phase_gate_yaw235/mujoco/robot.xml"))
d = mj.MjData(m)
feet = [m.geom(k+"_sole_box").id for k in ("left","right")]
sign = np.array(list(itertools.product([-1,1],repeat=3)))
bodies = ["left_foot","right_foot","base_link","left_hand","right_hand"]

def geometry():
    return np.array([d.geom_xpos[i]+(sign*m.geom_size[i])@d.geom_xmat[i].reshape(3,3).T for i in feet])

def separation(x):
    # SAT: face normals plus pairwise edge cross products
    axes = x[:,[4,2,1]]-x[:,0:1]
    axes /= np.linalg.norm(axes,axis=2,keepdims=True)
    normals = np.vstack([axes.reshape(-1,3),np.cross(axes[0,:,None],axes[1,None]).reshape(-1,3)])
    normals = normals[np.linalg.norm(normals,axis=1)>1e-8]
    normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    u,w = x@normals.T
    return np.maximum(u.min(0)-w.max(0),w.min(0)-u.max(0)).max()

def derive(k,rate):
    a = np.load(M/(k+"_isaac50.npz"))
    t = a["time"].astype(float)
    sample = np.minimum(np.arange(int(np.ceil(t[-1]/(.02*rate)))+1)*(.02*rate),t[-1])
    q = np.stack([np.interp(sample,t,col) for col in a["joint_pos"].T],1)
    v = np.gradient(q,.02,axis=0)
    names = a["joint_names"]
    idx = [m.joint(n).qposadr[0] for n in names]
    vi = [m.joint(n).dofadr[0] for n in names]
    root = np.tile(a["root_state_w"][0].astype(float),(len(q),1))
    def fk(i):
        d.qpos[:7] = root[i,:7]
        d.qpos[idx] = q[i]
        mj.mj_forward(m,d)
        return geometry()
    local = np.array([fk(i) for i in range(len(q))])
    if k=="000433":
        centers = local[:,0].mean(1)
        root[:,:2] += centers[0,:2]-centers[:,:2]
        # Left planar anchor, unilateral clearance also at double support.
        root[:,2] += .00015-local[...,2].min((1,2))
        root[:,7:10] = np.gradient(root[:,:3],.02,axis=0)
    else:
        from travel import reconstruct
        reconstruct(root,local,sample,M,m,d,idx,q,OUT,rate)
    keys = []
    xyz = []
    for i in range(len(q)):
        xyz.append(fk(i))
        keys.append([d.body(b).xpos.copy() for b in bodies])
    xyz = np.array(xyz)
    z = xyz[...,2].min(2)
    sat = np.array(list(map(separation,xyz)))
    target = np.concatenate([q[np.minimum(np.arange(len(q))+i,len(q)-1)] for i in (0,2,5,10)]
                            + [root[:,[3,4,5,6,2]]],1)
    assert all(np.isfinite(x).all() for x in (q,v,keys,target,root,xyz,sat))
    assert np.allclose(q[[0,-1]],a["joint_pos"][[0,-1]])
    print(k,rate,len(q),abs(v).max(),z.min(),sat.min(),(sat<0).sum(),z.max(0),flush=True)
    if k=="000433":
        assert z.min()>-.002 and abs(v).max()<6.5 and sat.min()>=0
    np.savez(OUT/("kick.npz" if k=="000433" else f"travel{rate}.npz"),q=q,v=v,keys=keys,target=target,
             root=root,names=names,bodies=bodies,xyz=xyz,sat=sat,sample=sample)

if __name__=="__main__":
    derive("000433",.7)

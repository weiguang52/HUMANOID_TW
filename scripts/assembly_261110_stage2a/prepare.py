"""Run from repository root with mass_v2/python_cpu.sh."""
import itertools
from pathlib import Path
import mujoco as mj
import numpy as np

V = Path("validation_artifacts")
OUT = V/"assembly_261110_stage2a_smoke"
a = np.load(V/"assembly_261110_stage0/motions50/000113_isaac50.npz")
m = mj.MjModel.from_xml_path(str(V/"assembly_261110_v20_phase_gate_yaw235/mujoco/robot.xml"))
d = mj.MjData(m)
t = a["time"].astype(float)
assert np.allclose(t, np.arange(len(t))*.02, atol=1e-6)
sample = np.minimum(np.arange(int(np.ceil(t[-1]/.014))+1)*.014, t[-1])
q = np.stack([np.interp(sample,t,col) for col in a["joint_pos"].T],1)
v = np.gradient(q,.02,axis=0)
assert np.allclose(q[[0,-1]],a["joint_pos"][[0,-1]]) and abs(v).max()<6.5
names = a["joint_names"]
idx = [m.joint(n).qposadr[0] for n in names]
bodies = ["left_foot","right_foot","base_link","left_hand","right_hand"]
corners = np.array(list(itertools.product([-1,1],repeat=3)))
root = a["root_state_w"][0].copy()
assert np.allclose(a["root_state_w"],root)
def forward(x):
    d.qpos[:7] = root[:7]
    d.qpos[idx] = x
    mj.mj_forward(m,d)
    return min((d.geom(g).xpos+(corners*m.geom(g).size)@d.geom(g).xmat.reshape(3,3).T)[:,2].min()
               for g in ("left_sole_box","right_sole_box"))
lift = .00015-min(map(forward,q))
root[2] += lift
keys = []
for x in q:
    assert forward(x)>0
    keys.append([d.body(b).xpos.copy() for b in bodies])
# Reference relative to the fixed initial frame. Last sample held at endpoint.
target = np.concatenate([q[np.minimum(np.arange(len(q))+i,len(q)-1)] for i in (0,2,5,10)]
                        + [np.tile(np.r_[root[3:7],root[2]],(len(q),1))],1)
assert all(np.isfinite(x).all() for x in (q,v,keys,target,root))
np.savez(OUT/"wave.npz",q=q,v=v,keys=keys,target=target,root=root,names=names,bodies=bodies)
print(len(q),sample[-1],lift,abs(v).max())

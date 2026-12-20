import os,csv,json
os.environ.setdefault("TW_CLIP","000433")
import numpy as np
import mujoco as mj
from replay import run,m,qa,a,out,names
from derive import geometry,d
C=out.with_name("assembly_261110_stage2a_step3a")
current=os.environ["TW_CLIP"] in ("kick_xy025","walk1828")
if current:
    C=out
loads={}
def observe(i,state):
 f=np.zeros(2)
 for j,c in enumerate(state.contact):
    for side,g in enumerate(("left_sole_box","right_sole_box")):
        if {c.geom1,c.geom2}=={m.geom(g).id,m.geom("floor").id}:
            w=np.zeros(6)
            mj.mj_contactForce(m,state,j,w)
            f[side]+=abs((c.frame.reshape(3,3).T@w[:3])[2])
 loads[i]=f
run(observe)
isa={r["control_step"]:r["mean_terminal_foot_Fz_N"] for r in map(json.loads,open(out/"play.jsonl"))}
if current:
    forces=np.loadtxt(out/"isaac_fz.csv",delimiter=",",ndmin=2)
    assert len(forces)==len(np.load(out/"isaac.npy"))
    isa=dict(enumerate(forces[:,1:]))
with open(C/"support.csv","w") as file:
 w=csv.writer(file)
 w.writerow("engine,t,lat_mm,fore_mm,outside_lat_mm,outside_fore_mm,Lfoot_rad,hip_roll_rad,left_Fz,right_Fz,left_share,left_gap_mm,right_gap_mm,com_x_mm,com_y_mm".split(","))
 for label,rows in [("ref",a["q"] if current else a["q"][:76]),("isaac",np.load(out/"isaac.npy")),("mj",np.load(out/"states.npy"))]:
    for i,row in enumerate(rows):
        if label=="mj":d.qpos[:]=row
        else:
            d.qpos[:7]=a["root"][i,:7] if label=="ref" else row[:7]
            d.qpos[qa]=row if label=="ref" else row[7:37]
        mj.mj_forward(m,d)
        g=d.geom("left_sole_box")
        com=d.subtree_com[m.body("base_link").id,:2]*1000
        axis=g.xmat.reshape(3,3)[:2,0]
        axis=axis/np.linalg.norm(axis)
        rel=com-g.xpos[:2]*1000
        lat,fore=rel@np.array([[axis[1],-axis[0]],axis])
        f=(isa if label=="isaac" else loads if label=="mj" else {}).get(i,[np.nan]*2)
        ratio=f[0]/sum(f) if sum(f)>1e-5 else np.nan
        w.writerow([label,i*.02,lat,fore,max(0,abs(lat)-16.5),max(0,abs(fore)-37),*[d.qpos[qa[names.index(n)]] for n in ("Lfoot_joint","left_hip_roll_joint")],*f,ratio,*geometry()[...,2].min(1)*1000,*com])
rows=list(csv.reader(open(C/"support.csv")))
if current:
    forces=np.loadtxt(out/"isaac_fz.csv",delimiter=",",ndmin=2)
    assert len(forces)==len(np.load(out/"isaac.npy"))
    isa=dict(enumerate(forces[:,1:]))
with open(C/"support.csv","w") as f:
 writer=csv.writer(f,lineterminator="\n")
 writer.writerow(rows[0])
 for row in rows[1:]:
    writer.writerow([row[0]]+[round(float(x),5 if j in (6,7,10) else 3) for j,x in enumerate(row[1:],1)])

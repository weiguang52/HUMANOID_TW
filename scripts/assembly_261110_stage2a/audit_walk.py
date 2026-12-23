"""Step 2A-4a. CPU-only replay with read-only physics-step instrumentation."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="",TW_CLIP="walk1828")
import hashlib,json,itertools
from pathlib import Path
import numpy as np
import sys
variant = next((k for k in ("rot4","sep100","sep36","budget6k","local6","slow7","ex8","warm9","margin10a","margin10b") if "--"+k in sys.argv), None)
if variant:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/("assembly_261110_"+variant)))
import replay as r
from replay import mj,m,out,a,qa,da,legs,names

dest=out.parent if variant else out.parent.with_name("assembly_261110_stage2a_step4a")
dest.mkdir(exist_ok=True)
final=json.loads((out/"final.json").read_text())
for file in ["model_final.pt","policy.pt"]:
    assert hashlib.sha256((out/file).read_bytes()).hexdigest()==final[file]
feet=[m.geom(k+"_sole_box").id for k in ("left","right")]
ref=a["root"]
ts=np.arange(len(ref))*20
yaw_ref=np.unwrap(2*np.arctan2(ref[:,6],ref[:,3]))
fk=mj.MjData(m)

def sample(qpos,ms):
    fk.qpos[:]=qpos
    mj.mj_forward(m,fk)
    R=fk.body("base_link").xmat.reshape(3,3)
    yaw=np.arctan2(-R[0,1],R[1,1])
    dy=yaw-np.interp(ms,ts,yaw_ref)
    x,y=(fk.geom_xpos[feet[1]]-fk.geom_xpos[feet[0]])[:2]*1000
    return [qpos[1]*1000,np.interp(ms,ts,ref[:,1])*1000,
            np.degrees(np.arctan2(np.sin(dy),np.cos(dy))),x,x*np.cos(yaw)+y*np.sin(yaw),
            np.degrees(np.arccos(np.clip(fk.body("chest").xmat[8],-1,1))),
            np.degrees(np.arccos(np.clip(R[2,2],-1,1)))]

rows=[]
original=mj.mj_step
def step(model,d):
    original(model,d)
    ms=len(rows)+1
    touch=any({c.geom1,c.geom2}==set(feet) for c in d.contact)
    rows.append([ms,int(touch),*sample(d.qpos,ms),*abs(d.qfrc_applied[da][legs])])
mj.mj_step=step
try:
    r.run(lambda i,d: None)  # checks every saved pose, skips rendering and writes
finally:
    mj.mj_step=original
v=np.array(rows)
assert len(v)==final["ticks"] and v[:,1].sum()==final["sole_contact_ticks"]
if not variant:
    assert len(v)==3013 and v[:,1].sum()==198
np.testing.assert_allclose(v[19::20,2],np.load(out/"states.npy")[1:,1]*1000,atol=1e-5)
labels=[names[i].replace("_joint","") for i in legs]
np.savetxt(dest/"ticks.csv",v,delimiter=",",fmt="%.8g",comments="",
           header="ms,contact,y_mm,ref_y_mm,yaw_err_deg,world_mm,lat_mm,chest_deg,base_deg,"+",".join(labels))
def first(mask):
    ix=np.flatnonzero(mask)
    return int(ix[0]+1) if len(ix) else None
events={k:first(mask) for k,mask in [
    ("yaw10",abs(v[:,4])>10),("yaw20",abs(v[:,4])>20),("contact",v[:,1]>0),
    ("leg57",v[:,9:].max(1)>=.57),("chest15",v[:,7]>15),("base15",v[:,8]>15),
    ("base_limit",v[:,8]>np.degrees(.8)),("ahead50",v[:,2]-v[:,3]>50),
    ("behind50",v[:,2]-v[:,3]<-50),("near42",v[:,6]<42),("narrow33",v[:,6]<33)]}
edges=np.diff(np.r_[0,v[:,1],0])
runs=[[int(i+1),int(j)] for i,j in zip(*[np.where(edges==s)[0] for s in (1,-1)])]
print(events,runs)
for j in (5,6):
    print("min",j,v[:,j].min(),v[:,j].argmin()+1)
ix=sorted(set([1,250,500,750,1000,1500,2000,2500,3000,len(v)]+[i for i in events.values() if i]+[(events["contact"] or 0)+j for j in [-100,-20,-1,1,20,100]]))
for i in ix:
    if 0<i<=len(v):
        x=v[i-1]
        print(i,*np.round([x[1],x[2]-x[3],*x[4:9],x[9:].max()],2),labels[x[9:].argmax()])
data=np.genfromtxt(out/"support.csv",delimiter=",",names=True,dtype=None,encoding="utf8")
segments=[]
thresholds={}
for engine in ("isaac","mj"):
    if engine=="isaac":
        raw=np.load(out/"isaac.npy")
        tau=abs(raw[:,37:67][:,legs])
        vals=[]
        for i,row in enumerate(raw):
            pose=np.zeros(m.nq)
            pose[:7]=row[:7]
            pose[qa]=row[7:37]
            vals.append(sample(pose,20*i))
        vals=np.array(vals)
    else:
        vals=np.vstack([sample(np.load(out/"states.npy")[0],0),v[19::20,2:9]])
        tau=np.vstack([np.zeros(14),v[19::20,9:]])
    thresholds[engine]=[next((i*.02 for i,x in enumerate(vals[:,2]) if abs(x)>limit),None) for limit in (10,20)]
    f=data[data["engine"]==engine]
    assert len(f)==len(vals)
    for lo in range(0,len(vals)-1,50):
        hi=min(lo+50,len(vals)-1)
        w=vals[lo:hi+1]
        t=tau[lo+1:hi+1]
        fz=f[lo+1:hi+1]
        l,rgt=fz["left_Fz"],fz["right_Fz"]
        tags=np.where(l+rgt<.01,"-",np.where(l>.8*(l+rgt),"L",np.where(rgt>.8*(l+rgt),"R","D")))
        seq="".join(tag for tag,_ in itertools.groupby(tags))
        hits=(t>=.57).sum(0)
        top={labels[j]:int(hits[j]) for j in np.argsort(-hits) if hits[j]}
        row=[engine,lo/50,hi/50,*np.round([*(w[-1,:2]-w[0,:2]),w[:,2].mean(),w[:,2].min(),w[:,2].max(),w[:,4].min(),100*l.sum()/(l+rgt).sum()],2).tolist(),seq,top]
        segments.append(row)
        print(row)
for i in range(0,len(v),1000):
    j=min(i+1000,len(v))
    x=v[i:j]
    print(i,"1k",int(x[:,1].sum()),round(x[:,6].min(),2),{labels[k]:int(n) for k,n in enumerate((x[:,9:]>=.57).sum(0)) if n})
(dest/"audit.json").write_text(json.dumps(dict(first_yaw_10_20_s_50hz=thresholds,min_world_mm=v[:,5].min(),min_heading_mm=v[:,6].min(),events_ms=events,contact_runs_inclusive_ms=runs,
    columns="engine start_s end_s dy_mm ref_dy_mm yaw_mean_deg yaw_min_deg yaw_max_deg min_lat_mm left_share_pct support_sequence joint_samples_ge_0.57Nm".split(),
    segments=segments),indent=2)+"\n")

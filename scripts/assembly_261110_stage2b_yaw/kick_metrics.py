"""Compare the same lowest sole corner clearance and torso frame in both engines."""
import json
import hashlib
import subprocess
import numpy as np
import mujoco as mj
from derive import OUT,m,d,geometry

import os
case=os.getenv("TW_CLIP")
if case in ("kick_xy025","walk1828"):
    OUT=OUT.with_name("assembly_261110_stage2b_step4b")/os.environ["EVAL_CLIP"]
a = np.load(OUT/"kick.npz")
idx = [m.joint(n).qposadr[0] for n in a["names"]]
result = json.loads((OUT/"metrics.json").read_text())
ref = a["xyz"][...,2].min(2)*1000
for engine,filename in (("isaac","isaac.npy"),("mujoco","states.npy")):
    states = np.load(OUT/filename)
    z,tilt,xy,yaw = [],[],[],[]
    hand=[]
    for row in states:
        if engine=="isaac":
            d.qpos[:7] = row[:7]
            d.qpos[idx] = row[7:37]
        else:
            d.qpos[:] = row
        mj.mj_forward(m,d)
        base=d.body("base_link")
        hand.append([(d.body(k).xpos-base.xpos)@base.xmat.reshape(3,3) for k in ("left_hand","right_hand")])
        tilt.append(np.degrees(np.arccos(np.clip(d.body("chest").xmat[8],-1,1))))
        z.append(geometry()[:,:,2].min(1)*1000)
        yaw.append(np.arctan2(-d.body("base_link").xmat[1],d.body("base_link").xmat[4]))
        xy.append(d.qpos[:2].copy())
    z = np.asarray(z)
    n = len(z)
    result[engine]["hands_mm"]= (1000*np.linalg.norm(hand-a["hands"][:n],axis=2).mean(0)).tolist()
    delta = z[:,1]-ref[:n,1]
    root=a["root"]
    dyaw=np.array(yaw)-2*np.arctan2(root[:n,6],root[:n,3])
    h=np.abs(np.degrees(np.arctan2(np.sin(dyaw),np.cos(dyaw))))
    length=lambda x: float(np.linalg.norm(np.diff(x,axis=0),axis=1).sum())
    result[engine].update(path_m=length(xy),ref_path_m=length(root[:,:2]),ref_prefix_m=length(root[:n,:2]),
        yaw_mean_deg=h.mean(),yaw_max_deg=h.max(),forward_m=float(xy[-1][1]-xy[0][1]),
        mean_xy_error_mm=np.linalg.norm(xy-root[:n,:2],axis=1).mean()*1000)
    result[engine].update(frames=n,chest_deg=max(tilt),right_max_error_mm=abs(delta).max(),
        right_peak_mm=z[:,1].max(),ref_peak_mm=ref[:,1].max(),
        right_peak_error_mm=abs(z[:,1].max()-ref[:n,1].max()),
        right_mae_mm=abs(delta).mean(),left_max_mm=z[:,0].max(),
        single_frames=int(((z[:,0]<=2)&(z[:,1]>10)).sum()),
        root_tracking_max_mm=np.linalg.norm(xy-a["root"][:n,:2],axis=1).max()*1000)
    np.savetxt(OUT/(engine+"_feet.csv"),np.c_[np.arange(n)*.02,ref[:n],z],delimiter=",",
               header="seconds,ref_L_mm,ref_R_mm,L_mm,R_mm")
for file in ("model_final.pt","policy.pt","front.mp4","side.mp4"):
    path = OUT/file
    result[file] = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix==".mp4":
        probe = subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
            "-show_entries","stream=codec_name,width,height,nb_read_frames,duration","-of","json",str(path)])
        stream = json.loads(probe)["streams"][0]
        assert stream["codec_name"]=="h264" and int(stream["nb_read_frames"])==result["mujoco"]["frames"]
        result[file+"_stream"] = stream
print(json.dumps(result,indent=2))
(OUT/"final.json").write_text(json.dumps(result,indent=2))

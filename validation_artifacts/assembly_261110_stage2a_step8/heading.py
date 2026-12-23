import numpy as np
from pathlib import Path
import json
w=Path(__file__).parent/"walk"
ref=np.load(w/"kick.npz")["root"]
def yaw(x):
    a,b,c,d=x[:,3:7].T
    return np.arctan2(2*(a*d-b*c),1-2*(b*b+d*d))
out={}
for key,f in [('isaac','isaac'),('mujoco','states')]:
    x=np.load(w/(f+'.npy'))
    offset=yaw(x)[0]-yaw(ref)[0]
    xy=x[:,:2]-x[0,:2]
    aligned=xy@np.array([[np.cos(offset),-np.sin(offset)],[np.sin(offset),np.cos(offset)]])
    err=np.abs(np.angle(np.exp(1j*(yaw(x)-yaw(ref)-offset)),deg=True))
    out[key]=dict(initial_deg=float(np.degrees(offset)),xy_m=xy[-1].tolist(),aligned_xy_m=aligned[-1].tolist(),aligned_yaw_mean_deg=float(err.mean()),aligned_yaw_max_deg=float(err.max()),aligned_xy_mae_mm=float(1000*np.linalg.norm(aligned-(ref[:,:2]-ref[0,:2]),axis=1).mean()))
print(json.dumps(out,indent=2))

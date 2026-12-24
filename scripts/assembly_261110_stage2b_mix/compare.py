from pathlib import Path
import json,sys,numpy as np
w=Path(sys.argv[1])
ref=np.load(w/"kick.npz")["root"]
def yaw(x):
    a,b,c,d=x[:,3:7].T
    return np.arctan2(2*(a*d-b*c),1-2*(b*b+d*d))
out={}
for key,f in [('isaac','isaac'),('mujoco','states')]:
    x=np.load(w/(f+'.npy'))
    assert np.isfinite(x).all()
    offset=yaw(x)[0]-yaw(ref)[0]
    xy=x[:,:2]-x[0,:2]
    aligned=xy@np.array([[np.cos(offset),-np.sin(offset)],[np.sin(offset),np.cos(offset)]])
    err=np.abs(np.angle(np.exp(1j*(yaw(x)-yaw(ref[:len(x)])-offset)),deg=True))
    forward=float(ref[-1,1]-ref[0,1])
    out[key]=dict(initial_deg=float(np.degrees(offset)),reference_forward_m=forward,aligned_xy_m=aligned[-1].tolist(),
                  forward_fraction=float(aligned[-1,1]/forward) if abs(forward)>.001 else None,
                  aligned_yaw_mean_deg=float(err.mean()),aligned_yaw_max_deg=float(err.max()),
                  aligned_xy_mae_mm=float(1000*np.linalg.norm(aligned-(ref[:len(x),:2]-ref[0,:2]),axis=1).mean()))
fz=np.loadtxt(w/"isaac_fz.csv",delimiter=",")
assert fz.shape==(len(np.load(w/"isaac.npy")),3) and np.isfinite(fz).all()
np.testing.assert_allclose(fz[:,0],np.arange(len(fz))*.02)
print(json.dumps(out,indent=2))

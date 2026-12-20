"""Inverse dynamics with unilateral friction pyramids, strict floating-base balance."""
import json
import numpy as np
import mujoco as mj
from scipy.optimize import linprog
from derive import OUT,m,d,feet,derive
from travel import runs

def audit(label):
    a = np.load(OUT/(label+".npz"))
    q,v,root,xyz,sat = (a[k] for k in ("q","v","root","xyz","sat"))
    names = a["names"]
    idx = [m.joint(n).qposadr[0] for n in names]
    vi = [m.joint(n).dofadr[0] for n in names]
    caps = np.where((np.arange(30)<12)|(np.arange(30)>=28),.6,.3)
    z = xyz[...,2].min(2)
    center = xyz.mean(2)
    yaw = np.unwrap(2*np.arctan2(root[:,6],root[:,3]))
    lateral = (center[:,1,0]-center[:,0,0])*np.cos(yaw)+(center[:,1,1]-center[:,0,1])*np.sin(yaw)
    support = np.zeros(len(q),int)
    if label!="kick":
        support = np.load(OUT/(label.replace("travel","support")+".npz"))["support"]
    slip = []
    for side in (0,1):
        for l,r in runs(support==side):
            slip.append(np.linalg.norm(center[l:r,side,:2]-center[l,side,:2],axis=1).max()*1000)
    velocities = np.zeros((len(q),m.nv))
    velocities[:,:6] = root[:,7:]
    velocities[:,vi] = v
    acc = np.gradient(velocities,.02,axis=0)
    tau = []
    ratios = []
    for i in range(len(q)):
        d.qpos[:7] = root[i,:7]
        d.qpos[idx] = q[i]
        d.qvel[:] = velocities[i]
        mj.mj_forward(m,d)
        d.qacc[:] = acc[i]
        f = np.zeros(m.nv)
        mj.mj_rne(m,d,1,f)
        f += m.dof_armature*d.qacc
        tau.append(abs(f[vi]))
        mats = []
        for g,points in zip(feet,xyz[i]):
            for point in points[points[:,2]<=.002]:
                J = np.zeros((3,m.nv))
                mj.mj_jac(m,d,J,None,point,m.geom_bodyid[g])
                mats.append(J.T@np.array([[1,-1,0,0],[0,0,1,-1],[1,1,1,1]]))
        if not mats:
            ratios.append(np.inf)
            continue
        B = np.hstack(mats)
        sol = linprog(np.r_[np.zeros(B.shape[1]),1],
                      A_ub=np.c_[np.vstack([B[vi],-B[vi]]),-np.tile(caps,2)],
                      b_ub=np.r_[f[vi],-f[vi]],A_eq=np.c_[B[:6],np.zeros(6)],b_eq=f[:6],
                      method="highs",bounds=(0,None))
        ratios.append(sol.fun if sol.success else np.inf)
    tau = np.array(tau)
    ratios = np.array(ratios)
    overlap = []
    for l,r in runs(sat<0):
        i = l+np.argmin(sat[l:r])
        overlap.append(dict(frames=[int(l),int(r-1)],seconds=[l*.02,(r-1)*.02],
                            source_s=a["sample"][i],depth_mm=-sat[i]*1000,
                            center_m=center[i].mean(0).tolist(),support=int(support[i])))
    result = dict(frames=len(q),peak_speed=abs(v).max(),joint=str(names[np.argmax(abs(v).max(0))]),
                  penetration_mm=max(0.,-z.min()*1000),both_high=int((z.min(1)>.002).sum()),
                  flight_frames=int((support<0).sum()),max_support_slip_mm=max(slip),
                  lateral_min_mm=lateral.min()*1000,overlap_frames=int((sat<0).sum()),overlap=overlap,
                  peak_free_leg=tau[:,caps==.6].max(),peak_free_upper=tau[:,caps==.3].max(),
                  balanced=int(np.isfinite(ratios).sum()),within_stall=int((ratios<=1).sum()),
                  path_m=np.linalg.norm(np.diff(root[:,:2],axis=0),axis=1).sum(),
                  yaw_span_deg=np.ptp(yaw)*180/np.pi)
    if label!="kick":
        info = np.load(OUT/(label.replace("travel","support")+".npz"))
        soft = info["soft"]
        result["prior_error_max_mm"] = np.linalg.norm(root[:,:2]-info["prior"],axis=1).max()*1000
        result["soft_slip_mm"] = max(np.linalg.norm((soft+center[:,s,:2]-root[:,:2])[l:r]-(soft+center[:,s,:2]-root[:,:2])[l],axis=1).max()*1000 for s in (0,1) for l,r in runs(support==s))
    print(label,{k:round(float(v),5) for k,v in result.items() if k not in ("joint","overlap")},flush=True)
    return result

if __name__=="__main__":
    for rate in (.5,.45):
        derive("000071",rate)
    (OUT/"audit.json").write_text(json.dumps({k:audit(k) for k in ("kick","travel0.5","travel0.45")},indent=2))

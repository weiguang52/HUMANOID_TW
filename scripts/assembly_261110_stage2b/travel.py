"""HumanML3D Y-up to robot Z-up. Root only. No pose edits."""
import json,hashlib
import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d

def runs(mask):
    edges = np.diff(np.r_[0,mask,0].astype(int))
    return list(zip(np.where(edges==1)[0],np.where(edges==-1)[0]))

def reconstruct(root,local,sample,M,m,d,idx,q,out,rate,source=None):
    src = source or json.loads((M/"000071_contract.json").read_text())["source"]
    assert hashlib.sha256(open(src["source_path"],"rb").read()).hexdigest()==src["sha256"]
    x = np.load(src["source_path"]).astype(float)
    time = np.arange(len(x))/src["source_fps"]
    def interp(y):
        return np.interp(sample,time,y)
    def unit(y):
        return y/np.linalg.norm(y,axis=1)[:,None]
    across = sum(unit((x[:,l]-x[:,r])[:,[0,2]]) for l,r in [(1,2),(16,17)])
    angle = gaussian_filter1d(np.unwrap(np.arctan2(-across[:,1],across[:,0])),1)
    yaw = interp(angle)-angle[0]
    def rotation(a):
        return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]).transpose(2,0,1)
    root[:,3] = np.cos(yaw/2)
    root[:,6] = np.sin(yaw/2)
    root[:,12] = np.gradient(yaw,.02)
    d.qpos[:7] = [0,0,0,1,0,0,0]
    d.qpos[idx] = 0
    mj.mj_forward(m,d)
    def segment(b,c):
        return np.linalg.norm(d.body(b).xpos-d.body(c).xpos)
    L = segment("left_hip_linkage","left_calf")+segment("left_calf","left_foot")
    scale = L/np.median(np.linalg.norm(x[:,1]-x[:,4],axis=1)+np.linalg.norm(x[:,4]-x[:,7],axis=1))
    prior = np.stack([-interp(x[:,0,0]),interp(x[:,0,2])],1)@rotation(-angle[:1])[0].T*scale
    prior -= prior[0].copy()
    centers = np.einsum("nij,nfj->nfi",rotation(yaw),local.mean(2)[:,:,:2])
    z = local[...,2].min(2)
    root[:,2] += .00015-z.min(1)
    source_low = interp(x[:,[7,8,10,11],1].min(1))
    # Only enclosed source-air intervals have two measured landing boundaries.
    air = np.zeros(len(q),bool)
    for l,r in runs(source_low>.10) if source is None else []:
        if l==0 or r==len(q) or r-l<3:
            continue
        # Slowing the entire high-toe interval would imply multi-metre flights.
        # Infer airtime from scaled vertical excursion, centered on pelvis apex.
        pelvis = interp(x[:,0,1])
        peak = l+int(pelvis[l:r].argmax())
        height = scale*(pelvis[peak]-min(pelvis[l-1],pelvis[r]))
        half = int(round(np.sqrt(2*max(0,height)/9.81)/.02))
        l,r = max(l,peak-half+1),min(r,peak+half)
        if r-l<2:
            continue
        t = np.arange(1,r-l+1)*.02
        T = (r-l+1)*.02
        path = root[l-1,2]+(root[r,2]-root[l-1,2])*t/T+4.905*t*(T-t)
        if np.all(path>=root[l:r,2]-.00015):
            air[l:r] = True
            root[l:r,2] = path
    support = np.full(len(q),-1)
    p = prior.copy()
    s = -1
    for i in range(len(q)):
        if air[i]:
            s = -1
            continue
        low = np.argmin(z[i])
        if s<0 or z[i,s]-z[i,low]>.002:
            s = low
            anchor = centers[i,s]+prior[i]
        support[i] = s
        p[i] = anchor-centers[i,s]
    # Keep switches continuous, blending anchors over a narrow window.
    # Least-squares pelvis prior + stance lock + acceleration penalty.
    from scipy.sparse import eye,diags
    from scipy.sparse.linalg import spsolve
    n = len(p)
    D = diags([-1.,1.],[0,1],shape=(n-1,n)).tocsr()
    H = diags([1.,-2.,1.],[0,1,2],shape=(n-2,n)).tocsr()
    weight = diags(2000.*((support[1:]==support[:-1]) & (support[1:]>=0)))
    p = spsolve((eye(n)+D.T@weight@D+300*H.T@H).tocsc(),prior+D.T@weight@(D@p))
    for l,r in runs(air):
        p[l:r] = np.linspace(p[l-1],p[r],r-l+2)[1:-1]
    # Project to exact stance locks. Integrate across switches with the
    # smoothed switch displacement. Do not teleport to the next prior anchor.
    soft = p.copy()
    delta = np.diff(p,axis=0)
    for side in (0,1):
        lock = (support[1:]==side) & (support[:-1]==side)
        delta[lock] = -np.diff(centers[:,side],axis=0)[lock]
    root[:,:2] = np.vstack((np.zeros(2),np.cumsum(delta,axis=0)))
    root[:,7:10] = np.gradient(root[:,:3],.02,axis=0)
    np.savez(out/f"support{rate}.npz",support=support,soft=soft,air=air,prior=prior,yaw=yaw,scale=scale)

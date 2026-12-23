from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
h=Path("validation_artifacts/assembly_261110_stage2b_step1")
root=Path((h/"newlist").read_text().splitlines()[0]).parent
skip=set((h/"newlist").read_text().splitlines())
out=[]
for p in sorted(root.glob("[0-9]*.npy")):
 if str(p) in skip:continue
 x=np.load(p)
 if not 50<=len(x)<=162:continue
 def unit(y):return y/np.linalg.norm(y,axis=1)[:,None]
 a=sum(unit((x[:,l]-x[:,r])[:,[0,2]]) for l,r in [(1,2),(16,17)])
 y=gaussian_filter1d(np.unwrap(np.arctan2(-a[:,1],a[:,0])),1)
 if abs(y[-1]-y[0])<.32 or abs(np.diff(y)).max()*9>.45:continue
 f=x[:,7,1]-x[:,8,1]
 if not ((f>.035).any() and (f<-.035).any() and np.ptp(x[:,0,1])<.15 and np.linalg.norm(x[-1,0,[0,2]]-x[0,0,[0,2]])>1):continue
 out.append((y[-1]-y[0],p))
for y,p in sorted(out):print(p)

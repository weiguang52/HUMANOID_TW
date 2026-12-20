from pathlib import Path
import json,numpy as np
Y=Path('/root/gpufree-data/datasets/practice9/cpp_refresh_20261024')
pool=[]
for row in json.load(open(Y/'retarget_manifest.json'))['motions']:
 p=row['source_file']
 x=np.load(p)
 if not 55<=len(x)<=180: continue
 xy=x[:,0][:,[0,2]]
 dist=np.linalg.norm(xy[-1]-xy[0])
 path=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
 h=x[:,[7,8,10,11],1].min(1)
 f=x[:,7,1]-x[:,8,1]
 axis=x[:,1]-x[:,2]
 yaw=np.unwrap(np.arctan2(axis[:,2],axis[:,0]))
 if not (.65<dist/len(x)*20<1.6 and dist>.94*path and np.ptp(yaw)<1.1 and np.ptp(h)<.08 and np.ptp(x[:,0,1])<.13 and (f>.045).any() and (f<-.045).any()):continue
 pool.append((np.std(h)+np.std(x[:,0,1])+.02*np.ptp(yaw),p))
for _,p in sorted(pool)[:60]:print(p)

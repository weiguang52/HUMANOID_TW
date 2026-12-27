import os,sys,csv
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',TW_CLIP='walk1828',EVAL_CLIP='006437')
sys.path.insert(0,'scripts/assembly_261110_stage2b_yaw')
import replay as r
import numpy as np
from scipy.spatial.transform import Rotation as R
from derive import m,d,feet,mj
out=r.out.parent
root=r.out.parent
tau=[]
r.run(lambda i,s:tau.append(s.qfrc_applied[r.da].copy()))
def lat(row,e,y):
    if e=='mj':d.qpos[:]=row
    else:d.qpos[:7]=row[:7];d.qpos[r.qa]=row[7:37]
    mj.mj_forward(m,d)
    return 1000*(d.geom_xpos[feet[0]]-d.geom_xpos[feet[1]])@[-np.sin(y),np.cos(y),0]
turns=[]
frames=[]
for k in ['006437','002707','000879','001646','012196']:
    w=root/k
    a=np.load(w/'kick.npz')
    cmd=a['cmd']
    acc=np.gradient(cmd,.02,axis=0)
    u=abs(a['v'][:,12:28]).max(1)
    for e in ['isaac','mj']:
        x=np.load(w/('isaac.npy' if e=='isaac' else 'states.npy'))
        n=len(x)
        rot=R.from_quat(x[:,[4,5,6,3]])
        f=rot.as_matrix()[:,:,1]
        yaw=np.unwrap(np.arctan2(f[:,1],f[:,0]))
        roll,pitch,_=(rot*R.from_euler('z',np.pi/2)).as_euler('xyz',degrees=True).T
        vx,vy=np.gradient(x[:,:2],.02,axis=0).T
        v=np.c_[vx*np.cos(yaw)+vy*np.sin(yaw),vy*np.cos(yaw)-vx*np.sin(yaw)]
        dw=(rot[:-1].inv()*rot[1:]).as_rotvec()[:,2]/.02
        wz=np.r_[dw[0],(dw[:-1]+dw[1:])/2,dw[-1]]
        dist=np.array([lat(row,e,y) for row,y in zip(x,yaw)])
        if k=='006437':
            sat=abs(x[:,37:67] if e=='isaac' else np.array(tau))>=r.bank.stall-1e-6
            F=np.array([[float(j['left_Fz']),float(j['right_Fz'])] for j in csv.DictReader(open(w/'support.csv')) if j['engine']==e])
            for i in range(240,min(n,306)):
                frames.append([e,i*.02,*cmd[i],*acc[i],u[i],roll[i],pitch[i],*v[i],wz[i],100*sat[i,:12].mean(),100*sat[i,12:28].mean(),*F[i],dist[i]])
            print(e,'peak',u.max(),u[240:306].max(),'times',u.argmax()/50,(240+u[240:306].argmax())/50)
            continue
        ref=cmd[:n,2]
        tor=abs(x[:,37:49]) if e=="isaac" else np.vstack([np.zeros(12),np.loadtxt(w/"ticks.csv",delimiter=",",skiprows=1)[19::20,9:21]])
        assert len(tor) in (n,n+1)
        tor=tor[:n]
        stall=tor>=.6-1e-6
        mask=abs(ref)>.15
        steady=np.convolve(mask.astype(int),np.ones(21),mode='same')==21
        for name,h in [('all',mask),('core',steady)]:
            if not h.any():
                turns.append([k,e,name,0]+[float("nan")]*10)
                continue
            b=ref[h];z=wz[h]*np.sign(b);q=abs(b)
            turns.append([k,e,name,len(b),q.mean(),z.mean(),z.mean()/q.mean(),(q-z).mean(),np.mean(abs(q-z)),np.mean(dist[h]<45)*100,dist[h].min(),np.mean(np.gradient(yaw,.02)[h]*np.sign(b))/q.mean(),100*stall[h].mean(),100*stall[h][:,[2,8]].mean()])
for name,cols,rows in [('window','engine t ref_x ref_y ref_w ax ay alpha upper_peak roll pitch vx vy wz leg_sat_pct upper_sat_pct Fz_L Fz_R lat_mm',frames),('turns','clip engine mask n ref actual gain residual mae near_pct min_mm heading_gain leg_pct hip_yaw_pct',turns)]:
    with open(out/(name+'.csv'),'w') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(cols.split())
        for row in rows:writer.writerow([round(float(v),6) if not isinstance(v,str) else v for v in row])

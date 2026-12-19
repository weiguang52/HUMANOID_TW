"""CPU only. Run from project root with mass_v2/python_cpu.sh."""
import json,hashlib
from pathlib import Path
import numpy as np,mujoco as mj
from scipy.optimize import linprog
P=Path(__file__).resolve().parent
M=P.parent/'assembly_261110_stage0/motions50'
m=mj.MjModel.from_xml_path(str(P.parent/'assembly_261110_v20_phase_gate_yaw235/mujoco/robot.xml'))
d=mj.MjData(m)
feet=[m.geom(k+'_sole_box').id for k in ('left','right')]
sign=np.array(list(__import__('itertools').product([-1,1],repeat=3)))
contract=json.load(open('assets/assembly_261110/contract.json'))
def fmt(x):return '/'.join(f'{z:.2f}' for z in x)
def pct(x):return np.mean(x)*100
def line(*x):return '|'+'|'.join(map(str,x))+'|'
src=[];geo=[];dyn=[];details=[];edge=[];checks=[]
for k in ('000113','000433','000672','000071'):
 c=json.load(open(M/(k+'_contract.json')))
 for path,h in [(c['source']['source_path'],c['source']['sha256']),(c['native_file'],c['native_sha256'])]:
  assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
 a=np.load(M/(k+'_isaac50.npz'));q=a['joint_pos'].astype(float);v=a['joint_vel'].astype(float);acc=np.gradient(v,.02,axis=0)
 names=list(a['joint_names']);root=a['root_state_w']
 assert np.isfinite(q+v+acc).all() and np.ptp(root,axis=0).max()<1e-6 and np.all(q[:,28:]==0)
 assert np.allclose(np.diff(a['time']),.02,atol=1e-6)
 j=np.array([m.joint(n).id for n in names]);qi=m.jnt_qposadr[j];vi=m.jnt_dofadr[j]
 lim=np.array([contract['limits'][n] for n in names])
 margin=np.minimum(q-lim[:,0],lim[:,1]-q)
 assert margin.min()>-1e-6
 x=np.load(c['source']['source_path']);p=x[:,0][:,[0,2]]
 axis=x[:,2]-x[:,1];yaw=np.unwrap(np.arctan2(axis[:,2],axis[:,0]))
 src.append(line(k,len(x),len(q),fmt([np.linalg.norm(p[-1]-p[0]),np.linalg.norm(p-p[0],axis=1).max(),np.linalg.norm(np.diff(p,axis=0),axis=1).sum()]),fmt([np.ptp(x[:,0,1]),np.ptp(yaw)*180/np.pi]),round(root[0,2]*1000,2)))
 edge.append(line(k,round(pct(margin<=.01),3),round(pct((margin<=.01).any(1)),2),c['clipped_fraction'],fmt(q[0,-2:]),round(np.max(abs(v)),4),names[np.argmax(abs(v).max(0))]))
 leg=np.array([i<12 or i>=28 for i in range(30)]);caps=np.where(leg,.6,.3)
 dist=[];xyz=[];tau=[[],[]];loads=[[],[]]
 for t in range(len(q)):
  d.qpos[:7]=root[t,:7];d.qpos[qi]=q[t]
  for idx,r in enumerate([1.,.7]):
   d.qvel[:]=0;d.qvel[vi]=v[t]*r
   mj.mj_forward(m,d);d.qacc[:]=0;d.qacc[vi]=acc[t]*r*r
   f=np.zeros(m.nv);mj.mj_rne(m,d,1,f)
   f+=m.dof_armature*d.qacc
   tau[idx].append(abs(f[vi]))
   if idx==0:
    corners=np.array([d.geom_xpos[i]+(sign*m.geom_size[i])@d.geom_xmat[i].reshape(3,3).T for i in feet]);xyz.append(corners);axes=d.geom_xmat[feet].reshape(2,3,3).transpose(0,2,1)
    cross=np.cross(axes[0,:,None,:],axes[1,None,:,:]).reshape(-1,3)
    normals=np.vstack([axes.reshape(-1,3),cross])
    normals=normals[np.linalg.norm(normals,axis=1)>1e-8]
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    u,w=corners@normals.T
    dist.append(max((u.min(0)-w.max(0)).max(),(w.min(0)-u.max(0)).max()))
    mats=[]
    for i,pts in zip(feet,corners):
     for pt in pts[pts[:,2]<=corners[:,:,2].min()+.002]:
      J=np.zeros((3,m.nv));mj.mj_jac(m,d,J,None,pt,m.geom_bodyid[i])
      mats.append(J.T@np.array([[1,-1,0,0],[0,0,1,-1],[1,1,1,1]]))
    B=np.hstack(mats)
   A=np.vstack([B[vi],-B[vi]])
   sol=linprog(np.r_[np.zeros(B.shape[1]),1],A_ub=np.c_[A,-np.tile(caps,2)],b_ub=np.r_[f[vi],-f[vi]],A_eq=np.c_[B[:6],np.zeros(6)],b_eq=f[:6],method='highs')
   loads[idx].append(sol.fun if sol.success else np.inf)
 xyz=np.array(xyz);z=xyz[:,:,:,2].min(2);cent=xyz.mean(2);gap=cent[:,1,0]-cent[:,0,0]
 err=np.max(abs(z-a['sole_min_heights']))
 assert np.all(q>=m.jnt_range[j,0]-1e-6) and np.all(q<=m.jnt_range[j,1]+1e-6)
 print(k,'MJ violations',pct(((q<m.jnt_range[j,0]-1e-6)|(q>m.jnt_range[j,1]+1e-6)).any(1)),'over',[(names[i],round(max(abs(v[:,i])),2)) for i in range(30) if max(abs(v[:,i]))>6.5],'fk',err,'root',root[0,:7],'limit diff',abs(lim-m.jnt_range[j]).max(),flush=True)
 for i in range(2):
  g=z[:,i];speed=np.linalg.norm(np.diff(cent[:,i,:2],axis=0),axis=1)*50
  near=(abs(g[:-1])<=.002)&(abs(g[1:])<=.002)
  geo.append(line(k,'LR'[i],fmt(np.percentile(g*1000,[0,5,50,95,100])),fmt([pct(g<-.002),pct(g>.002)]),int(near.sum()),fmt([np.median(speed[near]),max(speed[near])]) if near.any() else '—'))
 checks.append(line(k,fmt([min(gap)*1000,pct(gap<.033),pct((z>.002).all(1)),pct((z<-.002).any(1)),err*1000,min(dist)*1000,pct(np.array(dist)<=0)])))
 for i,r in enumerate([1.,.7]):
  T=np.array(tau[i]);L=np.array(loads[i])
  dyn.append(line(k,r,round(abs(v).max()*r,4),round(pct((abs(v)*r>6.5).any(1)),2),'/'.join('%.5f'%x for x in [T[:,leg].max(),T[:,~leg].max()]),round(pct((T>caps).any(1)),2),fmt([pct(np.isfinite(L)),pct(L<=1)])))
 for i,n in enumerate(names):details.append(line(k,n,*[round(float(vv),5) for vv in [abs(v[:,i]).max(),abs(v[:,i]).max()*.7,margin[:,i].min(),np.max(tau[0],0)[i],np.max(tau[1],0)[i]]]))
def table(h,rows):return '\n'.join([h,'|'+'---|'*(h.count('|')-1),*rows])
out=[table(h,r) for h,r in [
('|ID|Source frames|50Hz frames|Net/max/path m|Pelvis height range m / hip-axis span deg|Fixed z mm|',src),
('|ID|Near limit samples %|Near limit frames %|Clipped fraction|Ankle roll L/R rad|Peak speed|Joint|',edge),
('|ID|Foot|Min height mm min/P5/P50/P95/max|Below/above %|Near-ground pairs|Median/max horizontal m/s|',geo),
('|ID|Min lateral mm / below 33 mm % / both airborne % / penetration % / FK error mm / SAT margin mm / touching %|',checks),
('|ID|Rate|Peak rad/s|Over speed %|RNE leg/upper Nm|Over torque %|Support feasible / within stall %|',dyn),
('|ID|Joint|Speed 1x|Speed 0.7x|Margin rad|Torque 1x|Torque 0.7x|',details)]]
(P/'tables.md').write_text('\n\n'.join(out)+'\n')

"""Compare recorded Isaac and deterministic CPU MuJoCo replay."""
from diagnostic_s2s_probe import *
from scipy.spatial.transform import Rotation as R
import ast,itertools
O=ROOT/'validation_artifacts/assembly_261110_v11_physics'
A=STATE.parent/'yaw_weight_v11_seed42_v1_evaluation'
B=STATE.parent/'cpu_v11_physics'
j=json.loads((A/'result.json').read_text())
assert j['checkpoint_sha256']==json.loads((EVIDENCE/'raw_validation.json').read_text())['checkpoint_sha256']
x=np.load(A/'trajectory.npz')
X={n:x[n][:100,[1,41]].astype(float) for n in ['root','action','joints','torque','foot_force','valid']}
usd=json.loads((O/'usd.json').read_text())
def save(name,z):
 (O/(name+'.json')).write_text(json.dumps(z,default=lambda v:v.tolist(),allow_nan=False,indent=1))
def rot(q):return R.from_quat(np.roll(q,-1,axis=-1))
def pose(q):return np.r_[q[2],(rot(q[3:7])*R.from_euler('z',90,degrees=True)).as_euler('xyz',degrees=True)]
meta,m,d,qa,da,_=make()
names=meta['joint_names']
assert names==j['joint_names']
soles=[m.geom(n+'_sole_box').id for n in ('left','right')]
init={}
corners=np.array(list(itertools.product([-1,1],repeat=3)))
for i in soles:
 n=m.geom(i).name
 a=next(v for k,v in usd.items() if k.endswith('/'+n))
 get=lambda key:np.array(ast.literal_eval(a['xformOp:'+key]))
 b=m.geom_bodyid[i]
 z=d.geom_xpos[i,2]+(corners*m.geom_size[i]@d.geom_xmat[i].reshape(3,3).T)[:,2]
 zu=d.xpos[b,2]+rot(d.xquat[b]).apply(get('translate')+rot(get('orient')).apply(corners*get('scale')/2))[:,2]
 init[n]=dict(mj_min_z=z.min(),usd_min_z_shared_link_FK=zu.min(),mj_depth=max(0,-z.min()),usd_depth=max(0,-zu.min()),size_delta=get('scale')-2*m.geom_size[i],offset_delta=get('translate')-m.geom_pos[i],rotation_delta_rad=(rot(get('orient'))*rot(m.geom_quat[i]).inv()).magnitude())
print(init)
save('parameters',dict(initial=init,root=d.qpos[:7],columns=['armature','damping','frictionloss','stiffness'],joints={n:dict(isaac_config=[.0002,.002,.01,0],mj=[m.dof_armature[h],m.dof_damping[h],m.dof_frictionloss[h],m.jnt_stiffness[m.joint(n).id]]) for n,h in zip(names,da)},contacts={m.geom(i).name:[m.geom_friction[i],int(m.geom_condim[i]),m.geom_solref[i],m.geom_solimp[i]] for i in soles+[m.geom('floor').id]}))
for l,(case,index) in enumerate([('stand',1),('left005',41)]):
 t=j['trials'][index]
 assert t['case']==case and t['phase']==.125 and X['valid'][:,l].all()
 order=[t['motor_joint_names'].index(n) for n in names]
 meta,m,d,qa,da,_=make()
 z=np.load(B/'nominal'/'1'/case/(case+'.npz'))
 q=z['qpos'][:2000];tau=z['tau'][:2000]
 print(case,'action error',abs(z['control'][0,-60:-30]-X['action'][0,l]).max())
 rows=[dict(s=0,shared_nominal=pose(d.qpos),q=d.qpos[qa].copy(),tau=None,Fz=None)]
 forces=[];speeds=[];jac=np.empty((3,m.nv))
 for k,u in enumerate(tau):
  d.qfrc_applied[da]=u
  vel=d.qvel.copy()
  mujoco.mj_step(m,d)
  assert np.max(abs(q[k]-d.qpos))<1e-8
  F=np.zeros(2);V=np.zeros(2)
  for h,c in enumerate(d.contact):
   for side,i in enumerate(soles):
    if i not in c.geom or m.geom('floor').id not in c.geom:continue
    f=np.zeros(6);mujoco.mj_contactForce(m,d,h,f)
    load=abs((c.frame.reshape(3,3).T@f[:3])[2])
    mujoco.mj_jac(m,d,jac,None,c.pos,m.geom_bodyid[i])
    F[side]+=load;V[side]+=load*np.linalg.norm(jac[:2]@vel)
  forces.append(F);speeds.append(V/np.maximum(F,1e-9))
  if k%20!=19:continue
  a=k//20
  iq=X['joints'][a,l];it=X['torque'][a,l,order]
  rows.append(dict(s=(k+1)/1000,isaac=pose(X['root'][a,l]),mj=pose(q[k]),IsaacFz=X['foot_force'][a,l,:,2],mjFz=F,iq=iq,mq=q[k,qa],it=it,mt=u,dq=q[k,qa]-iq,dtau=u-it))
 F=np.array(forces);V=np.array(speeds)
 first={}
 for key,lim in [('dq',.01),('dtau',.05)]:
  for r in rows[1:]:
   for i in np.argsort(-abs(r[key])):
    if abs(r[key][i])>lim:first.setdefault(names[i],(r['s'],r[key][i]))
  print(key,list(first.items())[:5])
  save(case+key,first);first={}
 print('first ms',np.argmax(F>1,axis=0)+1,'peak',F.max(0),'slip mm',np.sum(V*(F>1),axis=0))
 for r in rows[1:]:
  if r['s'] in [.02,.2,.5,.8,1,1.2,1.5,2]:print(r['s'],np.round(np.r_[r['isaac'],r['mj'],r['IsaacFz'],r['mjFz']],3))
 save(case,dict(joints=names,rows=rows))
 np.savetxt(O/(case+'.csv'),np.c_[np.arange(1,len(F)+1),F,V],fmt='%.8g',delimiter=',',header='ms,FzL,FzR,vL_m_s,vR_m_s')

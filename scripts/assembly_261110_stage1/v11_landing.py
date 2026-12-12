"""CPU-only landing isolation and turn replay, run after v11_cpu_probe."""
from v11_cpu_probe import *
import types
from scipy.spatial.transform import Rotation
B=S/'cpu_v11_physics'
OUT=O/'landing'
OUT.mkdir(exist_ok=True)
def load(m,d):
 F=np.zeros(2)
 for h,c in enumerate(d.contact):
  for side,n in enumerate(('left_sole_box','right_sole_box')):
   if m.geom(n).id in c.geom and m.geom('floor').id in c.geom:
    f=np.zeros(6);mj.mj_contactForce(m,d,h,f)
    F[side]+=abs((c.frame.reshape(3,3).T@f[:3])[2])
 return F
def start(mode):
 meta,m,d,qa,da,bank=base.make()
 if mode=='hard':
  for n in ('floor','left_sole_box','right_sole_box'):
   i=m.geom(n).id;m.geom_solref[i]=[.002,1];m.geom_solimp[i,:3]=[.99,.999,.0001]
 if mode=="touch":
  d.qpos[2]-=.0003515; mj.mj_forward(m,d)
 if mode=='free':
  q=d.qpos.copy()
  for k in range(500):
   d.qfrc_applied[da]=bank.torque(q[qa],d.qpos[qa],d.qvel[da])
   mj.mj_step(m,d)
  d.time=0
  mj.mj_forward(m,d)
  print(mode,d.qpos[2],load(m,d),abs(d.qvel).max(),abs(q-d.qpos).max())
 return meta,m,d,qa,da,bank
def run(job):
 mode,case=job
 out=B/mode/'1'/case[0];out.mkdir(exist_ok=True,parents=True)
 g=dict(vars(base),make=lambda:start(mode),STATE=out,EVIDENCE=out)
 return types.FunctionType(base.run.__code__,g)(case,torch.jit.load(str(policy),map_location='cpu').eval(),.125)['duration_s']
if __name__=='__main__':
 with mp.get_context('fork').Pool(4) as p:
  print(p.map(run,[(mode,base.CASES[i]) for mode in ('free','touch') for i in (0,1,5,7)]))
 def state(q,w,F,joints,tau):
  r=Rotation.from_quat(np.roll(q[3:7],-1))*Rotation.from_euler('z',90,degrees=True)
  return np.r_[q[2],r.as_euler('xyz',degrees=True),w,F,joints,tau]
 A=S/'yaw_weight_v11_seed42_v1_evaluation'
 j=json.loads((A/'result.json').read_text())
 assert j['checkpoint_sha256']==json.loads((base.EVIDENCE/'raw_validation.json').read_text())['checkpoint_sha256']
 t=j['trials'][57]
 assert t['case']=='turn_left03' and t['phase']==.125
 meta,m,d,qa,da,_=start('nominal')
 names=meta['joint_names'];assert names==j['joint_names']
 idx=[t['motor_joint_names'].index(n) for n in names]
 x=np.load(A/'trajectory.npz')
 root,q,tau,F=[x[n][:65,57] for n in ('root','joints','torque','foot_force')]
 assert x['valid'][:65,57].all()
 zero=state(d.qpos,0,[np.nan]*2,d.qpos[qa],[np.nan]*30)
 turn={'isaac':{0:zero}}
 for i,r in enumerate(root):
  turn['isaac'][20*(i+1)]=state(r,r[12],F[i,:,2],q[i],tau[i,idx])
 f=open(OUT/'landing.md','w')
 print('### Phase .125, Fz L/R (N) at end of each indicated tick\n\n~~~\ncase mode duration(s) | 40 60 80 100 120 140 160 180 200 ms',file=f)
 for case in ('stand','forward005','left005','turn_left03'):
  for mode in ('nominal','touch','free','hard'):
   meta,m,d,qa,da,_=start(mode)
   a=np.load(B/mode/'1'/case/(case+'.npz'))
   u,q,w=a['tau'],a['qpos'],a['wz']
   forces=[]
   if case=='turn_left03':turn[mode]={0:state(d.qpos,0,load(m,d),d.qpos[qa],[np.nan]*30)}
   for k,v in enumerate(u[:1300 if case=='turn_left03' else 200],1):
    d.qfrc_applied[da]=v;mj.mj_step(m,d)
    assert np.max(abs(q[k-1]-d.qpos))<1e-8
    F=load(m,d)
    if 40<=k<=200 and k%20==0:forces.append('%.2f/%.2f'%tuple(F))
    if case=='turn_left03' and (k%20==0 or k==len(u)):
     turn[mode][k]=state(d.qpos,w[k-1],F,d.qpos[qa],v)
   print(case,mode,len(u)/1000,*forces,file=f)
 print('~~~',file=f);f.close()
 fmt=lambda a:' '.join('%.5f'%v for v in a)
 with open(OUT/'turn.md','w') as f:
  for mode in ('nominal','hard'):
   first={}
   for k,a in turn[mode].items():
    if not k or k%20:continue
    diff=abs(a[7:37]-turn['isaac'][k][7:37])
    for i in np.argsort(-diff):
     if diff[i]>.01:first.setdefault(i,k)
   ids=list(first)[:5]
   print('###',mode,'vs Isaac\n\nFirst five (>0.01 rad, ties by magnitude):',', '.join(names[i]+' @ '+str(first[i])+' ms' for i in ids),file=f)
   ids.extend(i for i,n in enumerate(names) if ('hip_yaw' in n or 'ankle_yaw' in n) and i not in ids)
   print('\nOrder:',', '.join(names[i] for i in ids),'\n\n~~~\nms engine z(m) roll pitch yaw(deg) world_wz(rad/s) L R(N) | q(rad) | tau(Nm)',file=f)
   for k in sorted(set(turn['isaac'])|set(turn[mode])):
    for engine in ('isaac',mode):
     if k not in turn[engine]:continue
     a=turn[engine][k]
     print(k,engine,fmt(a[:7]),'|',fmt(a[7:37][ids]),'|',fmt(a[37:][ids]),file=f)
   print('~~~',file=f)

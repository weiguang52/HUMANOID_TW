"""Diagnostic only. Explicit fixed exported policy, unmodified TBC model and ServoBank."""
from pathlib import Path
import sys,json,hashlib,os
from dataclasses import replace
import numpy as np,torch,mujoco
from s2s_adapter import Adapter,rotation,heading
ROOT=Path(__file__).resolve().parents[2];TBC=ROOT.parent/'Traditional_Balance_Control'
sys.path.insert(0,str(TBC))
from tbc.sim import ServoBank
from tbc.config import ActuationParams
STATE=Path(os.environ.get('TW_S2S_STATE','/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/diagnostic_s2s_probe'))
EVIDENCE=Path(os.environ.get('TW_S2S_EVIDENCE',str(ROOT/'validation_artifacts/assembly_261110_gate1/diagnostic_s2s_probe')))
MODEL=EVIDENCE/'robot.xml'
CASES=[('stand',0,0,0),('forward005',.05,0,0),('forward010',.1,0,0),('forward015',.15,0,0),('forward020',.2,0,0),('left005',0,.05,0),('right005',0,-.05,0),('turn_left03',0,0,.3),('turn_right03',0,0,-.3)]
def make():
 meta=json.loads((STATE/'isaac_contract.json').read_text());names=meta['joint_names']
 m=mujoco.MjModel.from_xml_path(str(MODEL));m.opt.timestep=.001
 d=mujoco.MjData(m)
 qa=np.array([m.jnt_qposadr[m.joint(n).id] for n in names]);da=np.array([m.jnt_dofadr[m.joint(n).id] for n in names])
 root=np.array(meta['root_default']);d.qpos[:7]=root[:7];d.qpos[qa]=meta['default'];d.qvel[:]=0
 mujoco.mj_forward(m,d)
 bank=ServoBank(names,ActuationParams())
 assert np.array_equal(bank.stall,np.array([.3 if n.startswith(('waist','neck','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist')) else .6 for n in names]))
 return meta,m,d,qa,da,bank
def sense(m,d,qa,da):
 R=rotation(d.qpos[3:7]);vel=np.zeros(6)
 mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,m.body('base_link').id,vel,0)
 return np.r_[R.T@vel[:3],R.T@np.array([0.,0.,-1.]),d.qpos[qa],d.qvel[da],d.qpos[3:7]]
def velocity(d):
 h=heading(d.qpos[3:7]);v=d.qvel[:3]
 return np.array([np.cos(h)*v[0]+np.sin(h)*v[1],-np.sin(h)*v[0]+np.cos(h)*v[1],v[2]])
def run(case,policy,phase=.125):
 name,vx,vy,wz=case;meta,m,d,qa,da,bank=make()
 a=Adapter(meta['joint_names'],meta['default'],meta['limits'],sense(m,d,qa,da),phase,gate_phase=os.getenv('TW_S2S_VARIANT') in ('v19_phase_gate','v20_phase_gate_yaw235','v22_vel_ori','v23_vel_reset','v24_vel_push','v25_vel_sym','v26_vel_sym_sep'))
 delayed=sense(m,d,qa,da);initial_heading=heading(d.qpos[3:7]);logs=[];control=[];failure=None
 for step in range(1000):
  command=np.array([vx,vy,wz],dtype=float)
  if wz==0:
   err=(initial_heading-heading(delayed[66:70])+np.pi)%(2*np.pi)-np.pi;command[2]=np.clip(err,-.5,.5)
  obs=a.observation(delayed,command,step)
  with torch.inference_mode():raw=policy(torch.tensor(obs)[None])[0].numpy()
  if not np.isfinite(raw).all():raise RuntimeError('nonfinite policy')
  target=a.action(raw);control.append(np.r_[d.time,obs,raw,target])
  for tick in range(20):
   a.applied=a.command.push(target);tau=bank.torque(a.applied,d.qpos[qa],d.qvel[da])
   d.qfrc_applied[:]=0;d.qfrc_applied[da]=tau
   mujoco.mj_step(m,d);delayed=a.sensor.push(sense(m,d,qa,da))
   R=rotation(d.qpos[3:7]);tilt=np.arccos(np.clip(R[2,2],-1,1))
   reasons=[]
   if d.qpos[2]<.14:reasons.append('low_root')
   if tilt>.8:reasons.append('tilt')
   for i in range(d.ncon):
    c=d.contact[i];g1,g2=int(c.geom1),int(c.geom2)
    if 'floor' not in (m.geom(g1).name,m.geom(g2).name):continue
    other=g2 if m.geom(g1).name=='floor' else g1
    if m.body(int(m.geom_bodyid[other])).name in ('base_link','chest','head'):
     f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
     if np.linalg.norm(f[:3])>.5:reasons.append('torso_contact')
   logs.append((d.time,d.qpos.copy(),d.qvel.copy(),tau.copy(),velocity(d),heading(d.qpos[3:7]),float((rotation(d.qpos[3:7])@d.qvel[3:6])[2]),a.applied.copy()))
   if reasons:failure={'time_s':float(d.time),'reasons':list(set(reasons))};break
  if failure:break
 times=np.array([v[0] for v in logs]);tau=np.array([v[3] for v in logs]);vel=np.array([v[4] for v in logs]);yaw=np.unwrap([v[5] for v in logs]);w=np.array([v[6] for v in logs])
 legs=np.array([not n.startswith(('waist','neck','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist')) for n in meta['joint_names']])
 clip=abs(tau)>=bank.stall*.999
 out=dict(case=name,command=[vx,vy,wz],phase=phase,duration_s=float(times[-1]),survived=failure is None,first_failure=failure,mean_velocity_m_s=vel.mean(0).tolist(),mean_yaw_rate_rad_s=float(w.mean()),xy_mae_m_s=abs(vel[:,:2]-[vx,vy]).mean(0).tolist(),yaw_mae_rad_s=float(abs(w-wz).mean()),heading_change_deg=float((yaw[-1]-initial_heading)*180/np.pi),motor_peak_Nm=abs(tau).max(0).tolist(),motor_stall_sample_percent=clip.mean(0).tolist(),leg_stall_sample_percent=float(clip[:,legs].mean()*100),physics_ticks=len(logs),joint_names=meta['joint_names'],scope='diagnostic_s2s_probe; first episode; partial duration failures not 20s metrics')
 out['motor_stall_sample_percent']=(clip.mean(0)*100).tolist()
 np.savez_compressed(STATE/(name+'.npz'),time=times,qpos=np.array([v[1] for v in logs]),qvel=np.array([v[2] for v in logs]),tau=tau,velocity=vel,heading=yaw,wz=w,applied=np.array([v[7] for v in logs]),control=np.array(control))
 (EVIDENCE/(name+'.json')).write_text(json.dumps(out,indent=2))
 print(name,out['duration_s'],out['first_failure'],out['mean_velocity_m_s'],flush=True)
 return out
if __name__=='__main__':
 assert json.loads((EVIDENCE/'alignment_verification.json').read_text())['passed']
 torch.set_num_threads(2)
 p=Path(os.environ.get('TW_S2S_POLICY',str(STATE.parent/'v11_gate1_five_seeds/seed42/export/policy.pt')));policy=torch.jit.load(str(p),map_location='cpu').eval()
 rows=[]
 for case in CASES:
  rows.append(run(case,policy));(STATE/'status').write_text('completed_'+str(len(rows))+'_of_9')
 contract=json.loads((EVIDENCE/'alignment_contract.json').read_text())
 for rel,h in contract['tbc_source_sha256'].items():assert hashlib.sha256((TBC/rel).read_bytes()).hexdigest()==h
 report={'type':'diagnostic_s2s_probe','variant':os.environ.get('TW_S2S_VARIANT','yaw_weight_v11'),'formal_gate1b':False,'rows':rows,'tbc_source_unchanged':True,'policy_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'phase':.125,'repetitions':1,'no_noise':True,'limitations':['single deterministic initial phase, not formal Gate1B','failures stop at first physics tick meeting termination','nominal evaluation sensor noise disabled to match Isaac PlayCfg']}
 (EVIDENCE/'result.json').write_text(json.dumps(report,indent=2));(STATE/'status').write_text('simulation_complete_pending_videos_and_audit')

"""Use unmodified TBC closed-loop control; only passively observe physics-tick data."""
from pathlib import Path
import sys,json,hashlib,subprocess,itertools
from dataclasses import replace,asdict
import numpy as np,mujoco
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW');TBC=ROOT.parent/'Traditional_Balance_Control'
sys.path.insert(0,str(TBC))
from tbc.sim import Simulation,SimConfig
from tbc.nominal_controller import NominalWalkingController
from tbc.motion import MotionReference
P=ROOT/'validation_artifacts/assembly_261110_mass_v2_closedloop'
pre=json.loads((P/'preflight.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def make(seed,duration,cap,model=None):
 cfg=SimConfig(duration=duration)
 cfg.noise.seed=seed
 cfg.act=replace(cfg.act,leg=replace(cfg.act.leg,stall_torque=cap))
 cfg.ctrl=replace(cfg.ctrl,gains=replace(cfg.ctrl.gains,step_min_lateral=.042))
 s=Simulation(cfg,model_path=model or P/'robot.xml')
 names=s.ctrl.kin_ik.act_joints
 with np.load(pre['nominal_source']) as a:
  nominal=MotionReference(a['time'],a['joint_pos'],a['joint_names'].tolist(),target_joint_names=names,root_pos=a['root_pos'],root_quat_xyzw=a['root_quat_xyzw'])
 s.ctrl=NominalWalkingController(s.m,cfg.ctrl,cfg.act,nominal_motion=nominal,root_frame='base_link',nominal_supports=['left','right'])
 assert names==s.ctrl.kin_ik.act_joints
 s.ctrl.set_upper_reference(np.zeros(len(s.ctrl.upper_idx)))
 s.reset()
 assert np.array_equal(s.ctrl.bal.half,np.array([.037,.0165]))
 assert s.cfg.act.cmd_delay==.010 and s.cfg.act.sense_delay==.005
 return s
def run(condition,seed,cap=.6):
 name=f"{condition['id']}_seed{seed}_cap{cap:.1f}"
 s=make(seed,condition['duration_s'],cap)
 names=s.ctrl.kin_ik.act_joints;legs=np.r_[s.ctrl.kin_ik.leg_idx['left'],s.ctrl.kin_ik.leg_idx['right']]
 s.at(0.,lambda c:c.walk(condition['speed_m_s'],steps=condition['steps']))
 initial=s.d.qpos.copy();motor=[];phases=[];poses=[]
 fids=[s.m.geom(n+'_sole_box').id for n in ['left','right']]
 fbids=[int(s.m.geom_bodyid[g]) for g in fids]
 signs=np.array(list(itertools.product([-1,1],repeat=3)))
 original=s.servo.torque
 def observed(qcmd,q,qd):
  tau=original(qcmd,q,qd)
  duty=s.servo.kp_u*(qcmd-q)-s.servo.kd_u*qd
  fz=np.zeros(2)
  for i in range(s.d.ncon):
   c=s.d.contact[i];g1,g2=int(c.geom1),int(c.geom2)
   if s.m.geom(g1).name!='floor' and s.m.geom(g2).name!='floor':continue
   other=g2 if s.m.geom(g1).name=='floor' else g1;b=int(s.m.geom_bodyid[other])
   if b in fbids:
    f=np.zeros(6);mujoco.mj_contactForce(s.m,s.d,i,f);fz[fbids.index(b)]+=abs((c.frame.reshape(3,3).T@f[:3])[2])
  heights=[float((signs*s.m.geom_size[g]@s.d.geom_xmat[g].reshape(3,3).T+s.d.geom_xpos[g])[:,2].min()) for g in fids]
  ph=s.ctrl.phase
  motor.append((float(s.d.time),tau.copy(),qd.copy(),abs(duty)>=1,abs(tau)>=s.servo.stall*.999,fz,heights,1 if ph.stance=='left' else -1 if ph.stance=='right' else 0,ph.kind=='ss',ph.t0,ph.t1,s.d.qpos[:7].copy()))
  return tau
 s.servo.torque=observed
 def control_callback(sim):
  ph=sim.ctrl.phase
  phases.append([sim.d.time-.005,{'stand':0,'ds':1,'ss':2,'final_ds':3}[ph.kind],1 if ph.stance=='left' else -1 if ph.stance=='right' else 0,ph.t0,ph.t1])
  poses.append(sim.d.qpos.copy())
 s.on_control_step=control_callback
 summary=s.run()
 mt=np.array([r[0] for r in motor]);tau=np.array([r[1] for r in motor]);qd=np.array([r[2] for r in motor]);pwm=np.array([r[3] for r in motor]);stalls=np.array([r[4] for r in motor]);fz=np.array([r[5] for r in motor]);heights=np.array([r[6] for r in motor])
 valid=mt<summary['t_fall']-1e-9 if summary['t_fall'] is not None else np.ones(len(mt),bool)
 phase=np.array(phases);completed=[]
 for row in phase[phase[:,1]==2]:
  _,_,stance,t0,t1=row
  if any(x['t0']==t0 and x['stance']==stance for x in completed):continue
  mask=(phase[:,1]==2)&(phase[:,2]==stance)&(phase[:,3]==t0)
  complete=bool(phase[mask,0].min()<=t0+.005+1e-9 and phase[mask,0].max()+.005>=t1-1e-9)
  mm=(mt>=t0)&(mt<t1)&valid;support=0 if stance==1 else 1
  completed.append(dict(stance=float(stance),t0=float(t0),t1=float(t1),complete_planned_phase=complete,phase_duration_s=float(t1-t0),physical_single_support_fraction=float(((fz[mm,support]>.2*s.m.body_mass.sum()*9.81)&(fz[mm,1-support]<.2*s.m.body_mass.sum()*9.81)).mean()) if mm.any() else None,swing_sole_peak_z_m=float(heights[mm,1-support].max()) if mm.any() else None))
 metrics=[]
 for j in legs:
  metrics.append(dict(joint=names[j],peak_Nm=float(abs(tau[valid,j]).max()),peak_percent_of_stall=float(abs(tau[valid,j]).max()/cap*100),stall_sample_percent=float(stalls[valid,j].mean()*100),pwm_full_duty_sample_percent=float(pwm[valid,j].mean()*100)))
 tf=s.L['t']+.005;cp=tf<summary['t_fall'] if summary['t_fall'] is not None else np.ones(len(tf),bool)
 velocity=(s.L['com_true'][cp][-1,:2]-s.L['com_true'][0,:2])/(tf[cp][-1]-.005)
 row=dict(id=name,condition=condition,seed=seed,leg_stall_Nm=cap,upper_stall_Nm=.3,ppo_steps=0,mass_kg=float(s.m.body_mass.sum()),summary=summary,recorded_duration_s=float(s.d.time),full_duration_no_fall=bool(not summary['fallen'] and len(s.L['t'])==round(condition['duration_s']/.005)),first_failure_cause='undetermined' if summary['fallen'] else None,motor_scope='1kHz strictly before first original TBC fall gate, or full duration when no fall; excludes retained0.8s postfall tail',prefall_motor_ticks=int(valid.sum()),joint_metrics=metrics,leg_stall_sample_percent=float(stalls[valid][:,legs].mean()*100),leg_any_joint_stall_tick_percent=float(stalls[valid][:,legs].any(1).mean()*100),actual_mean_velocity_prefall_xy_m_s=velocity.tolist(),initial_qpos=initial.tolist(),final_root_height_m=float(s.d.qpos[2]),nominal_source=s.ctrl.nominal_source,complete_single_support_phases=completed,controller_params=asdict(s.ctrl.p),actuation_params=asdict(s.cfg.act),sensor_noise=asdict(s.cfg.noise),source_model_sha256=pre['new_model_sha256'])
 np.savez_compressed(P/(name+'.npz'),**s.L,qpos=np.array(poses),phase_clock=phase,joint_names=np.array(names))
 np.savez_compressed(P/(name+'_motor.npz'),time=mt,tau=tau,qd=qd,pwm_saturated=pwm,torque_stall=stalls,foot_fz=fz,sole_min_z=heights,root_state=np.array([r[11] for r in motor]),stance=np.array([r[7] for r in motor]),single_support=np.array([r[8] for r in motor]))
 (P/(name+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
 print(name,'fall',summary['t_fall'],'stall%',row['leg_stall_sample_percent'],'v',velocity,'ss',sum(r['complete_planned_phase'] for r in completed),flush=True)
 return row
if __name__=='__main__':
 rows=[]
 for condition in pre['conditions']:
  for seed in pre['seeds']:
   rows.append(run(condition,seed))
   (P/'status.json').write_text(json.dumps({'completed':len(rows),'planned':6,'ppo_steps':0},indent=2))
 for path,h in pre['tbc_core_sha256'].items():assert sha(TBC/path)==h,path
 status=subprocess.check_output(['git','-C',str(TBC),'status','--porcelain','--untracked-files=no'],text=True)
 assert status==pre['tbc_tracked_status_before']
 out=dict(cases=rows,ppo_steps=0,tbc_core_unchanged=True,tbc_tracked_status_after=status,conditional_torque_controls_executed=False,conditional_controls_reason='Inspect baseline first; do not infer torque-limited cause solely from a fall.',all_trials_survived=all(r['full_duration_no_fall'] for r in rows),load_validation_status='Awaiting maintainer review; nonzero torque clipping and speed deficit disclosed',ppo_authorized=False,formal_gate1_executed=False)
 (P/'summary.json').write_text(json.dumps(out,indent=2)+'\n')

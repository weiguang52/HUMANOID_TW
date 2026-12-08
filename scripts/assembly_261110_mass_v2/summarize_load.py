"""Summarize measured data, separating loss of balance from later motor clipping."""
from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
P=Path('validation_artifacts/assembly_261110_mass_v2')
rows=[]
for engine in ['mujoco','isaac']:
 for side in ['left','right']:
  a=np.load(P/('lift_'+engine+'_'+side+'.npz'))
  q=a['root_state'];tau=np.abs(a['motor_torque'])
  tilt=np.rad2deg(np.arccos(np.clip(Rotation.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,2,2],-1,1)))
  lost=np.flatnonzero((tilt>30)|(q[:,2]<.8*.2738390105432276))
  end=int(lost[0]) if len(lost) else len(q)
  sat=np.flatnonzero((tau[:,:12]>=.99*.6).any(1))
  rows.append({'engine':engine,'support':side,'diagnostic_loss_time_s':end*.001,'first_near_stall_time_s':float(sat[0]*.001) if len(sat) else None,'leg_peak_before_loss_Nm':float(tau[:end,:12].max()),'leg_near_stall_before_loss':bool((tau[:end,:12]>=.99*.6).any()),'retained_posture':bool(not len(lost)),'pre_loss_joint_metrics':[{'joint':str(n),'peak_Nm':float(tau[:end,i].max()),'peak_percent_of_leg_stall':float(tau[:end,i].max()/.6*100),'near_stall_fraction':float((tau[:end,i]>=.99*.6).mean())} for i,n in enumerate(a['joint_names']) if i<12 or str(n) in ['Lfoot_joint','Rfoot_joint']]})
standing=[]
for engine,file in [('mujoco','standing_mujoco.json'),('isaac','standing_comparison.json')]:
 report=json.loads((P/file).read_text())
 for item in report['joint_torque_metrics']:
  item['tail_mean_abs_percent_of_leg_stall']=item['tail_mean_abs_Nm']/.6*100
 if engine=='mujoco':a=np.load(P/'standing_mujoco.npz');torque=a['motor_torque']
 else:a=np.load(P/'standing_isaac.npz');torque=np.load(P/'standing_isaac_torques.npy')
 for item in report['joint_torque_metrics']:
  i=a['joint_names'].tolist().index(item['joint'])
  item['near_stall_fraction']=float((abs(torque[:,i])>=.594).mean())
 report['root_height_retained_fraction']=report['final_root_z_m']/.2738390105432276
 report['joint_tail_rms_target_error_rad']=float(np.sqrt(np.mean((a['joint_pos'][-1000:]-np.array(json.loads((P/'standing_initial_state.json').read_text())['joint_pos']))**2)))
 report['engine']=engine;standing.append(report)
cpu=json.loads((P/'cpu_fk_com_audit.json').read_text())
isaac=json.loads((P/'isaac_runtime_mass_com.json').read_text())
c=np.array(cpu['com_checks'][1]['pin_com_world_m']);ic=np.array(isaac['initial_com_world_m'])
com_error=float(np.linalg.norm(c-ic));assert com_error<1e-6
out={'ppo_steps':0,'load_gate_passed':False,'new_model_training_authorized':False,'standing':standing,'support_transfer':rows,'actual_isaac_cpu_com_error_m':com_error,'mass_error_kg':abs(cpu['mujoco_mass_kg']-isaac['mass_kg']),'diagnostic_loss_definition':'First root tilt >30 deg OR root z <80% nominal. Used only for failure chronology, not a new acceptance gate.','minimum_non_saturating_leg_stall_Nm':None,'minimum_torque_reason':'Both engines lose balance before reaching 99% of stall. Isaac clips after loss. No successful single-support trajectory exists here, so no empirically justified minimum torque can be inferred. Do not promote cap or claim sufficiency.','scope':'Offline IK support transfer, fixed upper body, open-loop reference targets under real motor law on free base; not PPO, not a validated TBC feedback controller. Six seconds: 1s hold,2s transfer,1s lift,2s hold. Neither IK root pose nor COM is imposed during dynamics.'}
(P/'load_test_summary.json').write_text(json.dumps(out,indent=2)+'\n')
print('SUMMARY',com_error,[(r['engine'],r['support'],r['diagnostic_loss_time_s']) for r in rows])

"""Replay actual pulse torques against the same delayed DC law, not engine trajectories."""
from pathlib import Path
import json,math,numpy as np
R=Path(__file__).resolve().parents[2];P=R/'validation_artifacts/assembly_261110_stage0'
upper=('waist','neck','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist')
rows=[]
for prefix in ['servo_steps30','servo_steps30_interior']:
 ref=np.load(P/(prefix+'_mujoco.npz'))
 initial=ref['initial_joint_pos'] if 'initial_joint_pos' in ref else np.zeros(30)
 for engine in ['mujoco','isaac']:
  a=np.load(P/(prefix+'_'+engine+'.npz'));q=a['joint_pos'];v=a['joint_vel'];tau=a['motor_torque'];cmd=a['commands'];names=a['joint_names'].tolist()
  stall=np.array([.3 if n.startswith(upper) else .6 for n in names])
  init=initial.astype(np.float32).astype(float) if engine=='isaac' else initial
  before_q=np.concatenate([np.broadcast_to(init,(len(q),1,30)),q[:,:-1]],axis=1)
  before_v=np.concatenate([np.zeros((len(v),1,30)),v[:,:-1]],axis=1)
  delayed=np.concatenate([np.broadcast_to(init,(len(q),10,30)),cmd[:,:-10]],axis=1)
  # Quantize commanded values exactly as the real Torch adapter receives them.
  if engine=='isaac':delayed=delayed.astype(np.float32).astype(float)
  duty=np.clip((delayed-before_q)/math.radians(4),-1,1)
  expected=np.clip(stall*(duty-before_v/6.5),-stall,stall)
  error=float(np.max(np.abs(expected-tau)))
  precision=np.finfo(np.float32 if engine=='isaac' else np.float64).eps
  bound=float(8*precision*np.max(stall)*((np.max(abs(delayed))+np.max(abs(before_q)))/math.radians(4)+np.max(abs(before_v))/6.5+3))
  cap_excess=float(np.max(np.abs(tau)-stall))
  row={'protocol':prefix,'engine':engine,'torque_samples':int(tau.size),'max_law_error_Nm':error,'arithmetic_roundoff_bound_Nm':bound,'max_cap_excess_Nm':cap_excess,'passed':error<=bound and cap_excess<=bound}
  rows.append(row)
report={'passed':all(x['passed'] for x in rows),'checks':rows,'command_delay_ticks':10,'dt_s':.001,'scope':'Actual recorded motor torque replay at pre-step q/v with10ms command delay and name-based stall caps. Controller5ms sensing is a separate interface test; internal motor feedback is instantaneous per TBC. Does not assert identical physics-engine trajectories.','physics_steps_added':0,'ppo_steps':0}
(P/'actual_motor_law_replay.json').write_text(json.dumps(report,indent=2)+'\n')
print('ACTUAL_MOTOR_LAW_REPLAY',report,flush=True)
assert report['passed']

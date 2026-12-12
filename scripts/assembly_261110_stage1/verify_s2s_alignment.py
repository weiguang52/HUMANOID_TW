"""Numerical comparison against actual Isaac runtime trace, not a second hand specification."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,torch,mujoco
from diagnostic_s2s_probe import STATE,EVIDENCE,make,sense,velocity
from s2s_adapter import Adapter,Delay
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'assembly_261110'))
from servo_core import PhysicsDelay,servo_torque
meta=json.loads((STATE/'isaac_contract.json').read_text());trace=json.loads((STATE/'isaac_alignment_trace.json').read_text())
errors={'observation':0.,'bounded_action':0.,'sensor_delay':0.,'command_delay':0.,'servo_torque':0.}
for row in trace:
 a=Adapter(meta['joint_names'],meta['default'],meta['limits'],row['sensor'],row['phase_offset'])
 a.applied=np.array(row['applied']);obs=a.observation(np.array(row['sensor']),row['command'],row['step'])
 errors['observation']=max(errors['observation'],float(abs(obs-np.array(row['obs'])).max()))
 a.previous=np.array(row['previous_before']);target=a.action(row['input'])
 errors['bounded_action']=max(errors['bounded_action'],float(abs(target-row['processed']).max()))
rng=np.random.default_rng(23)
for n,key in [(5,'sensor_delay'),(10,'command_delay')]:
 initial=rng.normal(size=(1,30)).astype('float32');t=PhysicsDelay(n*.001,.001,1,30);a=Delay(n,initial[0])
 for step in range(50):
  value=rng.normal(size=(1,30)).astype('float32')
  ref=t.push(torch.tensor(value),initial=torch.tensor(initial)).numpy()[0]
  errors[key]=max(errors[key],float(abs(a.push(value[0])-ref).max()))
meta,m,d,qa,da,bank=make()
for _ in range(50):
 q=rng.normal(size=30);qd=rng.normal(size=30)*6;target=rng.normal(size=30)
 ref=servo_torque(torch.tensor(target),torch.tensor(q),torch.tensor(qd),torch.tensor(bank.stall)).numpy()
 errors['servo_torque']=max(errors['servo_torque'],float(abs(ref-bank.torque(target,q,qd)).max()))
# Check sensor values at an identical full state through MuJoCo kinematic accessors.
row=trace[0];d.qpos[:7]=np.array(row['root'])[:7];d.qpos[qa]=row['q'];d.qvel[:3]=row['root'][7:10]
from s2s_adapter import rotation
d.qvel[3:6]=rotation(d.qpos[3:7]).T@np.array(row['root'][10:13]);d.qvel[da]=row['qd'];mujoco.mj_forward(m,d)
sensor=sense(m,d,qa,da)
expected_gyro=rotation(d.qpos[3:7]).T@np.array(row['root'][10:13])
errors['mujoco_body_gyro']=float(abs(sensor[:3]-expected_gyro).max())
assert set(meta['joint_names'])==set(m.joint(i).name for i in range(1,m.njnt))
limit_error=float(abs(m.jnt_range[[m.joint(n).id for n in meta['joint_names']]]-np.array(meta['limits'])).max())
# Zero policy physics step: use exactly the default joint target and both queues.
meta,m,d,qa,da,bank=make();a=Adapter(meta['joint_names'],meta['default'],meta['limits'],sense(m,d,qa,da),.125)
target=a.action(np.zeros(30));zero=[]
for tick in range(20):
 a.applied=a.command.push(target);tau=bank.torque(a.applied,d.qpos[qa],d.qvel[da]);d.qfrc_applied[da]=tau;mujoco.mj_step(m,d);a.sensor.push(sense(m,d,qa,da));zero.append(a.applied.copy())
zero_delta=float(abs(np.array(zero)-meta['default']).max());errors['zero_policy_command_delta']=zero_delta
errors['physical_joint_limits']=limit_error
passed=all(v<2e-5 for v in errors.values())
report={'passed':passed,'errors':errors,'mujoco_vs_isaac_joint_limit_max_rad':limit_error,'limits_used':'Isaac actual limits applied to independent HUMANOID_TW model; TBC originals preserved','zero_policy_one_control_step':{'physics_ticks':20,'target_unchanged':zero_delta==0,'mujoco_final_root':d.qpos[:7].tolist(),'isaac_final_root':trace[0]['root'][:7],'root_max_state_difference':float(abs(d.qpos[:7]-trace[0]['root'][:7]).max()),'note':'physics states may differ between engines; this check requires identical control target, not identical contact integration'},'actual_isaac_samples':len(trace),'observation_dim':101,'joint_order_mapping_by_name':True}
(EVIDENCE/'alignment_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));assert passed

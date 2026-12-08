"""Independent saved-trace checks and report generation; no new simulation."""
from pathlib import Path
import json,hashlib,datetime,subprocess
import numpy as np,mujoco
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW')
TBC=ROOT.parent/'Traditional_Balance_Control'
P=ROOT/'validation_artifacts/assembly_261110_mass_v2_closedloop'
pre=json.loads((P/'preflight.json').read_text());summary=json.loads((P/'summary.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
checks=[];lines=[]
for row in summary['cases']:
 a=np.load(P/(row['id']+'.npz'));b=np.load(P/(row['id']+'_motor.npz'))
 expected=round(row['condition']['duration_s']/.001)
 assert len(b['time'])==expected
 assert np.isfinite(b['tau']).all() and np.isfinite(a['qpos']).all()
 assert np.max(abs(np.diff(b['time'])-.001))<1e-10
 assert a['qpos'].shape==(expected//5,37)
 assert not row['summary']['fallen']
 names=a['joint_names'].tolist()
 for item in row['joint_metrics']:
  i=names.index(item['joint'])
  assert abs(abs(b['tau'][:,i]).max()-item['peak_Nm'])<1e-12
  assert abs((abs(b['tau'][:,i])>=.6*.999).mean()*100-item['stall_sample_percent'])<1e-12
 ss=[x for x in row['complete_single_support_phases'] if x['complete_planned_phase']]
 if row['condition']['id']=='A':assert {x['stance'] for x in ss}=={-1.,1.}
 root=b['root_state'][:,2]
 row['root_height_min_m']=float(root.min());row['root_height_max_m']=float(root.max())
 row['max_swing_sole_height_complete_ss_m']=max(x['swing_sole_peak_z_m'] for x in ss)
 row['complete_planned_ss_count']=len(ss)
 row['max_joint_stall_sample_percent']=max(x['stall_sample_percent'] for x in row['joint_metrics'])
 checks.append(dict(id=row['id'],expected_physics_ticks=expected,actual_physics_ticks=len(b['time']),control_ticks=len(a['qpos']),saved_torque_metrics_recomputed=True,finite=True,completed_ss_count=len(ss)))
for f,h in pre['tbc_core_sha256'].items():assert sha(TBC/f)==h
assert subprocess.check_output(['git','-C',str(TBC),'status','--porcelain','--untracked-files=no'],text=True)==pre['tbc_tracked_status_before']
model=mujoco.MjModel.from_xml_path(str(P/'robot.xml'))
assert abs(model.body_mass.sum()-1.0942063020317092)<1e-9
now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
(P/'trace_validation.json').write_text(json.dumps(dict(timestamp=now,checks=checks,tbc_core_unchanged=True,ppo_steps=0),indent=2)+'\n')
(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
report=f"""# Issue23 mass_v2: unchanged TBC closed-loop load verification

Recorded {now}. Source decision: https://github.com/weiguang52/HUMANOID_TW/issues/23#issuecomment-7520200293

**Six baseline trials survived. Both support sides completed planned single-support phases. Some motor samples clip at0.6 Nm, and commanded0.05 m/s is NOT accurately tracked. This is load/retention evidence, not a formal Gate1 pass. Await maintainer confirmation; 0 PPO and no policy promotion.**

## Exact setup

- Unique branch tw/assembly-261110-rl. Only HUMANOID_TW test scripts/evidence changed. TBC tracked source/config/assets unchanged before/after and all tbc/*.py SHA256 checked.
- Imported TBC commit {pre['tbc_commit']}, unchanged NominalWalkingController + Simulation + ServoBank, all new optional upper FFs disabled, upper commands zero (legacy mode).
- Accepted S74x33 MuJoCo model from PR39-era silicone_sole_74x33_20261205; replaced only31 body inertial mass/COM/tensors with the accepted mass_v2 URDF values. Mesh paths resolved absolutely without changing mesh payloads.
- Geometry, collision sizes/poses/masks/friction, sites, joint limits/axes/origins, actuator mapping, damping/friction/armature compiled arrays all match accepted TBC source. Total mass {pre['total_mass_kg']:.12f} kg.
- Independent100-pose FK vs accepted mass_v2 Pinocchio: max {pre['random100_fk_position_m']:.3e} m / {pre['random100_fk_angle_rad']:.3e} rad.
- Same accepted A3 nominal frame0, explicit double support/base_link frame. NominalWalkingController derives COM height from the new mass distribution as its existing code specifies; no gain/IK/planner tuning.
- step_min_lateral=.042 m, S74x33 half=.037/.0165 m, gait SS=.30 s, DS=.10 s, step height15 mm, original fall gate tilt>45deg or IMU height<.15m.
- Legs0.6 Nm, upper0.3 Nm,6.5rad/s,1ms physics/5ms control,10ms command delay,5ms sensor delay, original encoder quantization and sensor noise. Seeds0/42/123.
- A:2s walk(0) in-place stepping. B:20s walk(.05),100-step budget to keep gait running throughout20s (not the earlier41-step16.16s source-window endpoint). Both commands start at t0, no warmup, source replay, or forced root trajectory.
- No TBC source monkeypatch: replace the Simulation instance's controller with the unchanged NominalWalkingController at construction. Observer wrappers only record returned control/torque and true contacts; they never feed truth to the controller or alter outputs.

## Six fixed baseline trials

Stall means abs(actual motor torque)>=99.9% of leg stall cap. Ratios are physics-tick x14-leg-joint samples, not trial failure rates. PWM full duty is reported separately per joint and is not identical to torque clipping.

|Condition/seed|Survived s|Leg peak Nm|Peak/stall %|Stall joint-samples %|Any leg stalled ticks %|Actual mean vx m/s|Complete planned SS|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for r in summary['cases']:
 peak=max(x['peak_Nm'] for x in r['joint_metrics'])
 report+=f"|{r['id']}|{r['recorded_duration_s']:.3f}|{peak:.6f}|{peak/.6*100:.3f}|{r['leg_stall_sample_percent']:.6f}|{r['leg_any_joint_stall_tick_percent']:.6f}|{r['actual_mean_velocity_prefall_xy_m_s'][0]:.6f}|{r['complete_planned_ss_count']}|\n"
report+="""
Complete planned SS is measured from the controller phase clock across the whole interval; this is not an assertion that both force thresholds switch instantaneously at phase boundaries. Per-phase true single-support fraction (support Fz>20% body weight and swing Fz<20%) and actual minimum sole-vertex height are recorded. These force thresholds are diagnostic, not a newly invented acceptance gate. The commanded swing is15mm; measured peaks must be reported as measured, not rounded up to15mm.

"""
for r in summary['cases']:
 phases=[x for x in r['complete_single_support_phases'] if x['complete_planned_phase']]
 report+=f"- {r['id']}: root z range {r['root_height_min_m']:.6f}–{r['root_height_max_m']:.6f} m; complete-SS swing-sole peak {r['max_swing_sole_height_complete_ss_m']*1000:.3f} mm; per-complete-phase physical single-support fraction range {min(x['physical_single_support_fraction'] for x in phases)*100:.2f}–{max(x['physical_single_support_fraction'] for x in phases)*100:.2f}%.\n"
report+="""
## Every hip/knee/ankle, each trial

All trials survive, so metrics cover the entire requested duration (2000 or20000 physics ticks). No postfall tail is counted. Torque peaks and cap percentages are recomputed from the saved physics traces.

|Trial|Joint|Peak Nm|Peak/stall %|Stall samples %|PWM full-duty samples %|
|---|---|---:|---:|---:|---:|
"""
for r in summary['cases']:
 for j in r['joint_metrics']:
  report+=f"|{r['id']}|{j['joint']}|{j['peak_Nm']:.6f}|{j['peak_percent_of_stall']:.4f}|{j['stall_sample_percent']:.6f}|{j['pwm_full_duty_sample_percent']:.6f}|\n"
report+="""
## Interpretation and authorization boundary

The earlier open-loop15mm reference collapsed; the unmodified feedback TBC system retains posture for all six current trials with the same0.6 Nm cap. This supports closed-loop load feasibility for these conditions, not hardware sufficiency, universal stability or a causal proof of why the earlier reference fell.

Some0.6 Nm clipping is real and disclosed. No trial falls, so the maintainer's condition of clearly stall-caused falls is absent: **do not run0.8/1.0 Nm controls and do not claim an experimentally measured minimum non-saturating torque**.

The20s forward mean vx is only about0.0045–0.0057m/s for0.05m/s requested; drift also exists in in-place stepping. Do not present these as speed tracking success or pass frozen RL Gate1. No controller gain/foot geometry/trajectory repair was made to hide this.

Pending: maintainer review of the load data and confirmation of the formal motor cap. Then, only when explicitly authorized, integrate mass_v2 into the opt-in RL task and prepare axis_decomposed_v5 (seed42,2500updates, only XY product->arithmetic mean, weight3). Formal9x16/5seedGate1 and MuJoCo zero-shot videos remain unexecuted.

## Reproduction

From the remote HUMANOID_TW repo on the data disk:

1. bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_mass_v2/prepare_tbc_load.py
2. bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_mass_v2/run_tbc_load.py
3. bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_mass_v2/report_tbc_load.py

Requires the unchanged adjacent Traditional_Balance_Control checkout at the recorded commit, its recorded accepted S74x33 model and nominal fixture. preflight.json includes all source hashes and full source paths. robot.xml contains absolute mesh dependencies; preserve/resolve these on a different server. No local data copies or datasets were introduced. No new videos are claimed.
"""
report+='\nInitialization limitation: unmodified TBC standing_pose uses accepted A3 nominal regularization and a model-derived COM target (0.297885m above soles). Actual initial root height is0.294805m, versus0.273839m in the previous open-loop diagnostic. Both feedback and initialization differ: this is NOT a single-factor causal comparison. Full initial qpos is recorded; no pose tuning followed observed results.\n'
(P/'README.md').write_text(report)
print('SAVED_TRACE_CHECKS_PASSED',len(checks),flush=True)

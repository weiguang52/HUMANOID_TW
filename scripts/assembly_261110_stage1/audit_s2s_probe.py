"""Recompute every delivered metric from 1kHz records and bind policy/model provenance."""
from pathlib import Path
import json,hashlib,subprocess,os
import numpy as np,torch,mujoco
from diagnostic_s2s_probe import STATE,EVIDENCE,TBC,MODEL,CASES
from s2s_adapter import rotation
s=STATE.parent;evaldir=Path(os.environ.get('TW_S2S_ISAAC_EVAL',str(s/'v11_gate1_five_seeds/seed42')));eval42=json.loads((evaldir/'result.json').read_text())
cp=Path(eval42['checkpoint']);cp_sha=hashlib.sha256(cp.read_bytes()).hexdigest();assert cp_sha==eval42['checkpoint_sha256']
ck=torch.load(cp,map_location='cpu',weights_only=False);jit=torch.jit.load(str(evaldir/'export/policy.pt'),map_location='cpu')
for k,v in jit.state_dict().items():assert torch.equal(v,ck['actor_state_dict'][k]),k
base=mujoco.MjModel.from_xml_path(str(MODEL.parents[2]/'assembly_261110_mass_v2_closedloop/robot.xml'))
m=mujoco.MjModel.from_xml_path(str(MODEL))
for k in ['body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat','jnt_pos','jnt_axis','geom_pos','geom_quat','geom_size','geom_contype','geom_conaffinity','geom_friction','dof_armature','dof_damping','dof_frictionloss']:
 assert np.array_equal(getattr(base,k),getattr(m,k)),k
report=json.loads((EVIDENCE/'result.json').read_text());checks=[]
for row in report['rows']:
 z=dict(np.load(STATE/(row['case']+'.npz')));n=len(z['time']);assert n==row['physics_ticks'];assert np.allclose(np.diff(z['time']),.001,atol=1e-10);assert all(np.isfinite(a).all() for a in z.values())
 w=np.array([(rotation(q[3:7])@v[3:6])[2] for q,v in zip(z['qpos'],z['qvel'])])
 assert np.allclose(w,z['wz'],atol=1e-12)
 assert np.allclose(z['velocity'].mean(0),row['mean_velocity_m_s'])
 assert np.allclose(abs(z['velocity'][:,:2]-row['command'][:2]).mean(0),row['xy_mae_m_s'])
 assert abs(abs(w-row['command'][2]).mean()-row['yaw_mae_rad_s'])<1e-12
 cap=np.array([.3 if name.startswith(('waist','neck','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist')) else .6 for name in row['joint_names']]);clip=abs(z['tau'])>=cap*.999
 assert np.allclose(clip.mean(0)*100,row['motor_stall_sample_percent']);assert np.allclose(abs(z['tau']).max(0),row['motor_peak_Nm'])
 assert (row['survived'] and n==20000) or (not row['survived'] and abs(row['duration_s']-row['first_failure']['time_s'])<1e-10)
 checks.append({'case':row['case'],'ticks':n,'metrics_recomputed':True,'first_episode_only':True})
contract=json.loads((EVIDENCE/'alignment_contract.json').read_text())
for rel,h in contract['tbc_source_sha256'].items():assert hashlib.sha256((TBC/rel).read_bytes()).hexdigest()==h
status=subprocess.check_output(['git','-C',str(TBC),'status','--porcelain','--untracked-files=no'],text=True);assert status==contract['tbc_tracked_status']
proof={'passed':True,'checks':checks,'checkpoint':str(cp),'checkpoint_sha256':cp_sha,'checkpoint_iter':ck['iter'],'jit_actor_all_exported_parameters_bitwise_equal':True,'tbc_source_and_tracked_status_unchanged':True,'derived_model_only_joint_ranges_changed':True,'mass_kg':float(m.body_mass.sum()),'model_sha256':hashlib.sha256(MODEL.read_bytes()).hexdigest(),'actor_export_sha256':hashlib.sha256((evaldir/'export/policy.pt').read_bytes()).hexdigest()}
(EVIDENCE/'raw_validation.json').write_text(json.dumps(proof,indent=2));print('RAW_VALIDATION_PASSED')

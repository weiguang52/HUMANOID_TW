"""Evidence audit. Explicit FK thresholds; no invented dynamics acceptance threshold."""
from pathlib import Path
import json,hashlib,numpy as np
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parents[2];P=R/'validation_artifacts/assembly_261110_stage0'
def read(n):return json.loads((P/n).read_text())
contract=json.loads((R/'assets/assembly_261110/contract.json').read_text());names=contract['joint_names'];limits=np.array([contract['limits'][n] for n in names])
clips=[];files=[]
for source in read('representative_source_manifest.json')['sources']:
 assert hashlib.sha256(Path(source['source_path']).read_bytes()).hexdigest()==source['sha256']
 c=source['id'];pin=np.load(P/'motions50'/(c+'_pin.npz'));a=np.load(P/'motions50'/(c+'_isaac50.npz'));report=read('motions50/'+c+'_isaac_audit.json');cpu=read('motions50/'+c+'_cpu_audit.json')
 assert a['joint_names'].tolist()==names and float(a['fps'])==50. and a['joint_pos'].shape==(report['frames'],30)
 assert np.isfinite(a['joint_pos']).all() and np.isfinite(a['body_pos_w']).all() and np.isfinite(a['body_quat_w']).all()
 assert np.array_equal(a['joint_pos'],pin['joint_pos']) and np.all(a['joint_pos'][:,28:]==0)
 assert np.all(a['joint_pos']>=limits[:,0]) and np.all(a['joint_pos']<=limits[:,1])
 pos=a['body_pos_w']-a['root_state_w'][:,:3,None].transpose(0,2,1)
 ref=pin['pin_original_28'];dp=np.linalg.norm(pos-ref[...,:3,3],axis=-1)
 quat=a['body_quat_w'];rot=Rotation.from_quat(quat[:,:,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(quat),31,3,3)
 dr=Rotation.from_matrix((np.swapaxes(ref[...,:3,:3],-1,-2)@rot).reshape(-1,3,3)).magnitude()
 assert dp.max()<1e-5 and dr.max()<1e-4 and cpu['passed_cpu'] and report['passed']
 assert report['initial_min_sole_height_m']>=0 and report['clipped_fraction']==0
 clips.append({'clip':c,'frames':len(quat),'fps':50,'export_npz_position_error_m':float(dp.max()),'export_npz_rotation_error_rad':float(dr.max()),'initial_min_sole_height_m':report['initial_min_sole_height_m'],'all_frame_min_sole_height_m':report['all_frame_min_sole_height_m'],'adapter_clipped_fraction':0.,'cpu_checks':cpu['checks']})
 for p in [P/'motions50'/(c+'_isaac50.npz'),P/'retarget_native90'/c/(c+'.npy')]:
  files.append({'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
assert '100% tests passed, 0 tests failed out of 23' in (P/'native_ctest_policy_restored.log').read_text()
assert int((P/'native_ctest_policy_restored.exit').read_text())==0 and int((P/'representative_fk_resume.exit').read_text())==0
initial_geometry=read('initial_all_collider_heights.json');assert initial_geometry['passed'] and initial_geometry['collider_count']==31
lfs=read('usd_lfs_receipt.json')
for row in lfs['files']:
 assert row['remote_download_hash_verified']
 assert hashlib.sha256((R/row['path']).read_bytes()).hexdigest()==row['oid']
motor_law=read('actual_motor_law_replay.json');assert motor_law['passed']
boundary=read('servo_steps30_comparison.json')['cases'];interior=read('servo_steps30_interior_comparison.json')['cases']
mirrors=read('isaac_one_step_mirror.json')
summary={'status':'measurement_complete_dynamic_consistency_requires_review','goal_complete':False,'ppo_steps':0,'native_ctest':{'passed':23,'total':23},'resampling_cpp_parity':read('native_resampling_cpp_audit.json'),'representative_clips':clips,'initial_all_31_colliders_passed':initial_geometry['passed'],'usd_all_five_independent_remote_hashes_verified':True,'geometry_and_inertial_audit_passed':read('asset_audit.json')['passed'],'static_support':read('standing_comparison.json'),'actual_motor_law_replay':motor_law,'dynamic_position_max_abs_rad':{'original_zero_boundary':max(x['active_joint_pos_rad']['max_abs'] for x in boundary),'additional_interior':max(x['active_joint_pos_rad']['max_abs'] for x in interior)},'dynamic_acceptance':'Parameter, delay and saturation contract tests pass. Cross-engine curves have residual solver/contact differences, especially original zero-limit boundary response. No numerical acceptance threshold was specified; report measurements for Gate0 review rather than invent a passing threshold. No Stage1 or PPO.','motion_scope':'Kinematic FK smoke in native fixed-base coordinates with one initial sole translation. Later negative sole heights are reported and not fixed per-frame; these exports do not establish dynamically executable walking or reconstruct global human root motion.','artifact_files':files,'evidence':{'ctest':'native_ctest_policy_restored.log','four_clips':'representative_retarget_run.json','fk':'representative_motion_isaac_audit.json','usd':'usd_lfs_receipt.json','boundary_curves':'servo_steps30_joint_pos.png','interior_curves':'servo_steps30_interior_joint_pos.png','standing':'standing_actual_comparison.png','mirror':'isaac_one_step_mirror.json'}}
(P/'stage0_current_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print('CURRENT_AUDIT_WRITTEN',len(clips),sum(x['frames'] for x in clips),'frames',sum(x['bytes'] for x in files),'artifact bytes',flush=True)

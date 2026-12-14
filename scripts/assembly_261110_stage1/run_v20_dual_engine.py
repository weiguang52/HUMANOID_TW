"""Explicitly authorized single seed only; stop after dual-engine diagnostic collection."""
from pathlib import Path
import json,subprocess,os,shutil,hashlib,traceback,datetime
ROOT=Path(__file__).resolve().parents[2]
S=Path('/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23')
T=S/'v20_phase_gate_yaw235_seed42_v1';I=S/'v20_phase_gate_yaw235_isaac_seed42';M=S/'v20_phase_gate_yaw235_mujoco_probe'
E=ROOT/'validation_artifacts/assembly_261110_v20_phase_gate_yaw235';ME=E/'mujoco'
PYCPU=ROOT/'scripts/assembly_261110_mass_v2/python_cpu.sh'
PYISAAC=ROOT/'scripts/assembly_261110_stage1/python.sh'
def status(s): (S/'v20_queue_status').write_text(s);print(datetime.datetime.now().isoformat(),s,flush=True)
def run(cmd,log,env=None):
 with open(log,'w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
def result(p):
 d=json.loads(p.read_text());assert d['status']=='completed',d.get('error');return d
def main():
 E.mkdir(exist_ok=True)
 assert not T.exists(), 'Fresh seed42 output must be unused'
 paths=list((ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110').glob('*.py'))
 paths += [ROOT/'scripts/assembly_261110_stage1'/n for n in ['train.py','evaluate.py','s2s_adapter.py','diagnostic_s2s_probe.py']]
 hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
 (E/'run_source_hashes.json').write_text(json.dumps(hashes,indent=2))
 assert shutil.disk_usage(S).free > 1024**3
 Z=S/'v20_zero_seed42'
 assert not Z.exists()
 status('zero_ppo_preflight')
 run(['bash',str(PYISAAC),'scripts/assembly_261110_stage1/train.py','--headless','--variant','v20_phase_gate_yaw235','--seed','42','--num-envs','4096','--zero-steps','32','--out',str(Z)],S/'v20_zero.log')
 pre=result(Z/'result.json')
 assert pre['ppo_updates_completed']==0 and pre['finite'] and pre['stand_balanced_left_right_air'][0]==1.
 shutil.copyfile(Z/'result.json',E/'zero.json')
 ref=S/'v19_zero_seed42'
 assert (ref/'agent.yaml').read_bytes()==(Z/'agent.yaml').read_bytes()
 def normalized(d):
  return [line for line in (d/'env.yaml').read_text().splitlines() if not line.startswith('audit_path:')]
 a,b=normalized(ref),normalized(Z)
 assert len(a)==len(b)
 diff=[(x,y) for x,y in zip(a,b) if x!=y]
 assert len(diff)==1 and tuple(x.strip() for x in diff[0])==('weight: 2.15','weight: 2.35'),diff
 (E/'config_diff.json').write_text(json.dumps(diff))
 if not (T/'result.json').exists():
  assert not T.exists(),'Existing interrupted run must be recovered explicitly, never silently replaced'
  status('training_seed42')
  run(['bash',str(PYISAAC),'scripts/assembly_261110_stage1/train.py','--headless','--variant','v20_phase_gate_yaw235','--seed','42','--num-envs','4096','--updates','2500','--out',str(T)],S/'v20_training.log')
 train=result(T/'result.json');assert train['ppo_updates_completed']==2500 and 'resume_checkpoint' not in train
 assert train['v20_play_physics_events_unchanged_vs_v11'] and train['finite']
 for name,h in hashes.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
 shutil.copyfile(T/'result.json',E/'training.json')
 run(['bash',str(PYCPU),'scripts/assembly_261110_stage1/audit_checkpoint.py','--checkpoint',str(T/'model_final.pt'),'--out',str(E/'checkpoint_audit.json')],S/'v20_checkpoint_audit.log')
 if not (I/'result.json').exists():
  assert not I.exists(),'Do not overwrite partial evaluation'
  status('isaac_144_trial_diagnostic')
  run(['bash',str(PYISAAC),'scripts/assembly_261110_stage1/evaluate.py','--headless','--checkpoint',str(T/'model_final.pt'),'--out',str(I),'--seed','42','--random-phases','--asset','mass_v2','--variant','v20_phase_gate_yaw235','--seconds','20','--repetitions','16'],S/'v20_isaac_evaluation.log')
 ev=result(I/'result.json');assert len(ev['trials'])==144 and ev['finite'] and ev['policy_updates']==2500
 shutil.copyfile(I/'result.json',E/'isaac_evaluation.json');shutil.copyfile(I/'phase_schedule.json',E/'phase_schedule.json')
 baseline=ROOT/'validation_artifacts/assembly_261110_gate1/diagnostic_s2s_probe'
 M.mkdir(exist_ok=True);ME.mkdir(exist_ok=True)
 for name in ['isaac_contract.json','isaac_alignment_trace.json']:shutil.copyfile(baseline/name,M/name)
 for name in ['robot.xml','alignment_contract.json']:shutil.copyfile(baseline/name,ME/name)
 contract=json.loads((ME/'alignment_contract.json').read_text());contract['reference_v11_policy_export_sha256']=contract.pop('policy_export_sha256');contract['policy_export_sha256']=hashlib.sha256((I/'export/policy.pt').read_bytes()).hexdigest();contract['interface_reused_from']=str(baseline);(ME/'alignment_contract.json').write_text(json.dumps(contract,indent=2))
 align=json.loads((baseline/'alignment_verification.json').read_text());align['v20_phase_alignment']=pre['phase_alignment'];align['reuse_scope']='v11 numerical deployment-interface audit; v20 PlayCfg physics/events/defaults identical verified in training preflight';align['reference']=str(baseline/'alignment_verification.json');(ME/'alignment_verification.json').write_text(json.dumps(align,indent=2))
 env=os.environ.copy();env.update({'TW_S2S_STATE':str(M),'TW_S2S_EVIDENCE':str(ME),'TW_S2S_POLICY':str(I/'export/policy.pt'),'TW_S2S_ISAAC_EVAL':str(I),'TW_S2S_VARIANT':'v20_phase_gate_yaw235','OMP_NUM_THREADS':'2'})
 if not (ME/'result.json').exists():
  status('mujoco_9_command_diagnostic')
  run(['bash',str(PYCPU),'scripts/assembly_261110_stage1/diagnostic_s2s_probe.py'],S/'v20_mujoco_probe.log',env)
 run(['bash',str(PYCPU),'scripts/assembly_261110_stage1/audit_s2s_probe.py'],S/'v20_mujoco_audit.log',env)
 status('rendering_18_diagnostic_videos')
 run(['bash',str(PYCPU),'scripts/assembly_261110_stage1/render_s2s_probe.py'],S/'v20_video_render.log',env)
 manifest=json.loads((ME/'video_manifest.json').read_text());assert len(manifest)==18
 checks=[]
 for row in manifest:
  v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,nb_read_frames,width,height,r_frame_rate,duration','-of','json',row['path']],text=True))['streams'][0]
  assert v['codec_name']=='h264' and int(v['nb_read_frames'])==row['frames'];checks.append({**row,'ffprobe':v})
 (ME/'video_encoding_audit.json').write_text(json.dumps({'passed':True,'videos':checks},indent=2))
 status('eight_phase_recheck')
 run(['bash',str(PYCPU),'scripts/assembly_261110_stage1/v20_phase_check.py'],S/'v20_phases.log',env)
 assert len(json.loads((S/'v20_phase_check.json').read_text()))==32
 shutil.copyfile(S/'v20_phase_check.json',ME/'eight_phases.json')
 run(['bash',str(PYCPU),'scripts/assembly_261110_stage1/v20_metrics.py'],S/'v20_compare.log')
 status('dual_engine_complete_pending_visual_review_and_report')
if __name__=='__main__':
 try:main()
 except BaseException:
  status('failed_preserved_outputs_manual_review_required');traceback.print_exc();raise

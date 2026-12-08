"""Independent saved-output audit for issue23; does not run physics or training."""
from pathlib import Path
import json,hashlib,subprocess,math
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
R=Path(__file__).resolve().parents[2];P=R/'validation_artifacts/assembly_261110_stage1';P.mkdir(exist_ok=True)
S=Path('/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/smoke4096_seed42_v1')
r=json.loads((S/'result.json').read_text());assert r['status']=='completed' and r['requested_envs']==4096 and r['ppo_updates_completed']==10
assert int((S/'process.exit').read_text())==0
rows=[json.loads(x) for x in (S/'timing_actuation.jsonl').read_text().splitlines()]
assert len(rows)==10 and rows[-1]['physics_tick']==4800 and rows[-1]['control_step']==240
assert all(all(x[k] for k in ['finite_state','finite_action','finite_reward','finite_observation']) for x in rows)
assert all(x['command_delay_ms_max']==10 and x['sensor_delay_ms_max']==5 and x['max_normalized_torque']<=1.000001 for x in rows)
ckpt=S/'model_final.pt';data=torch.load(ckpt,map_location='cpu',weights_only=False);count=[0]
def check(v):
 if isinstance(v,torch.Tensor):
  if v.is_floating_point():assert torch.isfinite(v).all()
  count[0]+=v.numel()
 elif isinstance(v,dict):
  for x in v.values():check(x)
 elif isinstance(v,(tuple,list)):
  for x in v:check(x)
 elif isinstance(v,float):assert math.isfinite(v)
check(data);assert data['iter']==9
ea=EventAccumulator(str(S),size_guidance={'scalars':0});ea.Reload();scalars={}
for tag in ea.Tags()['scalars']:
 vals=[{'step':x.step,'value':x.value} for x in ea.Scalars(tag)]
 assert all(math.isfinite(x['value']) for x in vals);scalars[tag]=vals
assert scalars
subprocess.run(['git','diff','--exit-code','c2df607d','--','validation_artifacts/assembly_261110_stage0','assets/assembly_261110'],check=True)
for x in json.loads((R/'validation_artifacts/assembly_261110_stage0/usd_lfs_receipt.json').read_text())['files']:
 assert hashlib.sha256((R/x['path']).read_bytes()).hexdigest()==x['oid']
r.update({'passed_preflight':True,'checkpoint':str(ckpt),'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest(),'checkpoint_iter':data['iter'],'checkpoint_all_tensors_finite':True,'checkpoint_tensor_elements_checked':count[0],'tensorboard_scalar_tags':len(scalars),'tensorboard_all_scalars_finite':True,'rl_transitions':4096*240,'physics_env_transitions':4096*4800,'control_transitions_per_wall_s':4096*240/r['run_wall_s'],'frozen_stage0_and_asset_unchanged':True,'stage1A_scope':'4096 env x10 PPO updates infrastructure smoke only; no20s performance claim, no five-seed training or Sim-to-Sim acceptance','stage1_full_goal_complete':False})
(P/'smoke4096_summary.json').write_text(json.dumps(r,indent=2)+'\n')
(P/'smoke4096_scalars.json').write_text(json.dumps(scalars,indent=2)+'\n')
print('SAVED_SMOKE_AUDIT',r,flush=True)

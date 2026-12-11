"""Resume fixed Gate1A queue without overwriting completed evidence."""
from pathlib import Path
import json,subprocess,datetime
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW');S=Path('/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23');G=S/'v11_gate1_five_seeds'
PY='/root/gpufree-data/conda_envs/env_supermimic/bin/python'
def run(cmd,log):
 with open(log,'w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
def valid(p):
 if not p.exists():return False
 a=json.loads(p.read_text());assert a['status']=='completed' and a['finite'],a
 return True
try:
 for seed in [42,0,123,2024,7]:
  T=S/f'yaw_weight_v11_seed{seed}_v1';E=G/f'seed{seed}'
  if not valid(T/'result.json'):
   assert seed!=42
   T.mkdir(exist_ok=True)
   cmd=['bash','scripts/assembly_261110_stage1/python.sh','scripts/assembly_261110_stage1/train.py','--headless','--num-envs','4096','--updates','2500','--seed',str(seed),'--variant','yaw_weight_v11','--out',str(T)]
   checkpoints=sorted(T.glob('model_[0-9]*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
   if checkpoints:
    ck=checkpoints[-1]
    run([PY,'scripts/assembly_261110_stage1/audit_checkpoint.py','--checkpoint',str(ck),'--out',str(T/'gate_resume_audit.json')],T/'gate_resume_audit.log')
    cmd+=['--resume',str(ck)]
    (T/'gate_resume_provenance.json').write_text(json.dumps({'checkpoint':str(ck),'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'rng_bitexact':False,'reason':'User-authorized recovery after server power loss'},indent=2))
   (G/'status').write_text(f'training_seed{seed}\n')
   run(cmd,T/'gate_resume_worker.log' if checkpoints else T/'worker.log')
   assert valid(T/'result.json')
  a=json.loads((T/'result.json').read_text());assert a['ppo_updates_completed']==2500
  if valid(E/'result.json'):
   assert len(json.loads((E/'result.json').read_text())['trials'])==144
   continue
  if E.exists():
   assert E.resolve().parent==G.resolve()
   E.rename(G/(E.name+'_interrupted_'+datetime.datetime.now().strftime('%Y%m%d%H%M%S')))
  run([PY,'scripts/assembly_261110_stage1/audit_checkpoint.py','--checkpoint',str(T/'model_final.pt'),'--out',str(G/f'checkpoint_seed{seed}.json')],G/f'checkpoint_seed{seed}.log')
  (G/'status').write_text(f'evaluating_seed{seed}\n')
  run(['bash','scripts/assembly_261110_stage1/python.sh','scripts/assembly_261110_stage1/evaluate.py','--headless','--checkpoint',str(T/'model_final.pt'),'--out',str(E),'--seed',str(seed),'--random-phases','--asset','mass_v2','--variant','yaw_weight_v11','--seconds','20','--repetitions','16'],G/f'evaluate_seed{seed}.log')
  assert valid(E/'result.json') and len(json.loads((E/'result.json').read_text())['trials'])==144
 (G/'status').write_text('gate1a_data_complete_pending_full_audit\n')
except BaseException:
 (G/'status').write_text('failed\n');raise

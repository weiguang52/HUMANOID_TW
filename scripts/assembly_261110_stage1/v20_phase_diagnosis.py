"""Run from repository root using python_cpu.sh."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import diagnostic_s2s_probe as b
import torch,json,hashlib,multiprocessing as mp,types
from pathlib import Path
S=b.STATE.parent
O=b.ROOT/'validation_artifacts/assembly_261110_v20_diagnosis'
O.mkdir(exist_ok=True)
B=S/'v20_cpu_phase'
tags={19:'v19_phase_gate',20:'v20_phase_gate_yaw235'}
torch.set_num_threads(1)
def setup(v,hard):
 tag=tags[v]
 os.environ['TW_S2S_VARIANT']=tag
 b.STATE=S/(tag+'_mujoco_probe')
 b.EVIDENCE=O.parent/('assembly_261110_'+tag)/'mujoco'
 b.MODEL=b.EVIDENCE/'robot.xml'
 def make():
  a=b.make()
  m=a[1]
  if hard:
   for n in ('floor','left_sole_box','right_sole_box'):
    i=m.geom(n).id
    assert m.geom_solref[i,0]==.004
    m.geom_solref[i,0]=.002
  return a
 return make
def trial(job):
 v,i,k,h=job
 make=setup(v,h)
 p=S/(tags[v]+'_isaac_seed42/export/policy.pt')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((b.EVIDENCE/'result.json').read_text())['policy_sha256']
 out=B/f'{v}_{i}_{k}_{h}'
 out.mkdir(exist_ok=True,parents=True)
 g=dict(vars(b),STATE=out,EVIDENCE=out,make=make)
 r=types.FunctionType(b.run.__code__,g)(b.CASES[i],torch.jit.load(str(p),map_location='cpu').eval(),k/8)
 print(job,r['case'],round(r['duration_s'],3),flush=True)
 return r
paired=[(v,i,k,0) for v in (19,20) for i in (5,7) for k in (2,3)]
hard=[(20,i,k,1) for i,k in [(5,2),(5,3),(7,2),(7,3),(7,4)]]
if __name__=='__main__':
 setup(20,0)
 old=json.loads((b.EVIDENCE/'eight_phases.json').read_text())
 with mp.get_context('fork').Pool(8) as pool:
  rows=pool.map(trial,paired+hard+[(20,i,k,0) for i in (2,3,4,6,8) for k in range(8)],chunksize=1)
 allrows=old+rows[13:]
 assert len(set((r['case'],r['phase']) for r in allrows))==72
 for r in rows[4:8]:
  assert any((a['case'],a['phase'],a['duration_s'])==(r['case'],r['phase'],r['duration_s']) for a in old)
 for n,rs in [('all72',allrows),('hard5',rows[8:13])]:
  (O/(n+'.json')).write_text(json.dumps(rs,indent=1))

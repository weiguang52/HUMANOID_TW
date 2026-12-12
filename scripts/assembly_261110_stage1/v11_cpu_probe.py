"""CPU sensitivity study. Run from repository root. Only write diagnostic outputs."""
import os,json,hashlib,multiprocessing as mp
from pathlib import Path
import diagnostic_s2s_probe as base
import torch,numpy as np,mujoco as mj
torch.set_num_threads(1)
S=base.STATE.parent
O=base.ROOT/'validation_artifacts/assembly_261110_v11_physics'
policy=S/'v11_gate1_five_seeds/seed42/export/policy.pt'
assert hashlib.sha256(policy.read_bytes()).hexdigest()==json.loads((base.EVIDENCE/'result.json').read_text())['policy_sha256']
def trial(args):
 case,variant,k=args
 name=case[0]
 out=S/'cpu_v11_physics'/variant/str(k)/name
 out.mkdir(parents=True,exist_ok=True)
 original=base.make
 def make():
  meta,m,d,qa,da,bank=original()
  for n in ['floor','left_sole_box','right_sole_box']:
   i=m.geom(n).id
   if variant=='hard':
    m.geom_solref[i]=[.002,1]
    m.geom_solimp[i,:3]=[.99,.999,.0001]
   if variant=='slide':
    m.geom_condim[i]=3
    m.geom_friction[i,1:]=0
  return meta,m,d,qa,da,bank
 import types
 g=dict(vars(base),make=make,STATE=out,EVIDENCE=out)
 run=types.FunctionType(base.run.__code__,g)
 row=run(case,torch.jit.load(str(policy),map_location='cpu').eval(),k/8)
 return [name,variant,k/8,round(row['duration_s'],3),row['survived'],row['first_failure'],row['leg_stall_sample_percent']]
if __name__=='__main__':
 jobs=[(c,v,k) for c in [base.CASES[i] for i in (0,1,5,7)] for v in ('nominal','hard','slide') for k in (range(8) if v=='nominal' else [1])]
 with mp.get_context('fork').Pool(6) as pool:
  rows=pool.map(trial,jobs,chunksize=1)
 (O/'trials.json').write_text(json.dumps(rows,indent=2))

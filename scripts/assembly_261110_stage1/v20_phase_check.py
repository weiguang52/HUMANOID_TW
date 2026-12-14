import diagnostic_s2s_probe as b
import torch,json,hashlib,multiprocessing as mp,types,tempfile
from pathlib import Path
S=b.STATE.parent
p=S/'v20_phase_gate_yaw235_isaac_seed42/export/policy.pt'
assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((b.EVIDENCE/'result.json').read_text())['policy_sha256']
torch.set_num_threads(1)
def trial(job):
 i,k=job
 with tempfile.TemporaryDirectory(dir=S) as tmp:
  g=dict(vars(b),STATE=Path(tmp),EVIDENCE=Path(tmp))
  r=types.FunctionType(b.run.__code__,g)(b.CASES[i],torch.jit.load(str(p),map_location='cpu').eval(),k/8)
  if i in (0,1):
   from v15_support import measure
   r.update(measure(Path(tmp)/(r["case"]+".npz")))
  print(r['case'],k,round(r['duration_s'],3),flush=True)
  return r
with mp.get_context('fork').Pool(8) as pool:
 rows=pool.map(trial,[(i,k) for i in (0,1,5,7) for k in range(8)],chunksize=1)
(S/'v20_phase_check.json').write_text(json.dumps(rows,indent=1))

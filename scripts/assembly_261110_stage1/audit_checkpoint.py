from pathlib import Path
import argparse,json,hashlib,torch
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
c=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
count=0;nonfinite=[]
def visit(x,path='checkpoint'):
 global count
 if isinstance(x,torch.Tensor) and x.is_floating_point():
  count+=x.numel()
  if not torch.isfinite(x).all():nonfinite.append(path)
 elif isinstance(x,dict):
  for k,v in x.items():visit(v,path+'/'+str(k))
 elif isinstance(x,(list,tuple)):
  for i,v in enumerate(x):visit(v,path+'/'+str(i))
visit(c)
r={'checkpoint':str(a.checkpoint),'sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),'iteration':c.get('iter'),'floating_elements_checked':count,'nonfinite_paths':nonfinite,'finite':not nonfinite,'scope':'Saved tensor integrity only, not locomotion acceptance.'}
assert count>0
a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
assert not nonfinite

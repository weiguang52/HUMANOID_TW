from pathlib import Path
import json,numpy as np
from audit_source_preflight import load,S
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0';c=json.loads((ROOT/'assets/assembly_261110/contract.json').read_text());names=c['joint_names'];links,joints,poses=load(ROOT/'assets/assembly_261110/assembly_261110_30dof_s74x33.urdf');rows=[]
def partner(n):
 if n=='Lfoot_joint':return 'Rfoot_joint'
 if n=='Rfoot_joint':return 'Lfoot_joint'
 if n.startswith('left_'):return 'right_'+n[5:]
 if n.startswith('right_'):return 'left_'+n[6:]
 return n
axes={}
for n in names:
 j=joints[n];axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');axes[n]=poses[j.find('child').get('link')][:3,:3]@axis/np.linalg.norm(axis)
for n in names:
 other=partner(n);expected=-S@axes[other];dot=float(axes[n]@expected);sign=1 if dot>=0 else -1
 rows.append({'name':n,'partner':other,'sign':sign,'axis_reflection_error_rad':float(np.arccos(np.clip(abs(dot),-1,1)))})
for r in rows:assert rows[names.index(r['partner'])]['sign']==r['sign']
report={'native_sagittal_plane':'x=0','joints':rows,'scope':'Mapping inferred from preserved native kinematics; records residual axis asymmetry rather than assuming exact geometry symmetry','max_axis_reflection_error_rad':max(r['axis_reflection_error_rad'] for r in rows)}
(P/'mirror_contract.json').write_text(json.dumps(report,indent=2)+'\n');print('MIRROR_MAPPING',len(rows),report['max_axis_reflection_error_rad'])

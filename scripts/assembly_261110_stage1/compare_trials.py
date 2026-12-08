"""Diagnostic comparison of final checkpoints; no acceptance threshold fitting."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW')
C=json.loads((ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110/robot_contract.json').read_text())
def summarize(path):
 r=json.loads((path/'result.json').read_text());assert r['status']=='completed' and r['protocol']=='first_episode_v1'
 with np.load(path/'trajectory.npz') as z:data={k:z[k] for k in ['valid','body_pos','body_quat','foot_force']}
 ids=[r['body_names'].index(n) for n in C['feet']]
 pos=data['body_pos'][:,:,ids];q=data['body_quat'][:,:,ids]
 qxyzw=np.concatenate((q[...,1:],q[...,:1]),axis=-1)
 mat=Rotation.from_quat(qxyzw.reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)
 points=np.einsum('tnfij,fkj->tnfki',mat,np.array(C['corners']))+pos[:,:,:,None,:]
 heights=points[...,2].min(-1)
 rows=[]
 for case in r['summaries']:
  trials=[t for t in r['trials'] if t['case']==case['case']]
  indices=[t['env'] for t in trials];valid=data['valid'][:,indices]
  weight=valid[:,:,None]
  denominator=float(valid.sum())
  unloaded=data['foot_force'][...,2][:,indices]<=.3
  raised=heights[:,indices]>.005
  rows.append({'case':case['case'],'survivors':sum(t['survived_full_duration'] for t in trials),
   'trials':len(trials),'mean_actual_velocity_m_s':np.mean([t['mean_velocity_m_s'] for t in trials],axis=0).tolist(),
   'xy_mae_m_s':np.mean([t['xy_velocity_mae_m_s'] for t in trials],axis=0).tolist(),
   'yaw_mae_rad_s':float(np.mean([t['yaw_rate_mae_rad_s'] for t in trials])),
   'unloaded_fraction_per_foot':(unloaded*weight).sum((0,1)).__truediv__(denominator).tolist(),
   'raised_over5mm_fraction_per_foot':(raised*weight).sum((0,1)).__truediv__(denominator).tolist(),
   'max_valid_sole_height_m':float(heights[:,indices][valid].max()),
   'mean_valid_duration_s':float(np.mean([t['valid_duration_s'] for t in trials])),
   'survivor_heading_target_error_deg_max':case['max_survivor_heading_target_error_deg']})
 return {'checkpoint_sha256':r['checkpoint_sha256'],'seconds':r['seconds'],'repetitions':r['repetitions'],'rows':rows}
a=summarize(args.baseline);b=summarize(args.candidate)
assert a['seconds']==b['seconds']==20 and a['repetitions']==b['repetitions']
assert [x['case'] for x in a['rows']]==[x['case'] for x in b['rows']]
out={'baseline':a,'candidate':b,'formal_acceptance':False,
 'scope':'All original first-episode samples; early failures retain partial duration. Phase repeats are not independent training seeds. No checkpoint selection.'}
args.out.write_text(json.dumps(out,indent=2)+'\n');print('COMPARISON_SAVED',args.out)

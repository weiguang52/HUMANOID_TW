"""Single-seed diagnostic only. Aggregate valid frames and trial MAE."""
from pathlib import Path
import json, numpy as np, sys
from scipy.spatial.transform import Rotation
from run_v20_dual_engine import ROOT, S, I, E, ME
def read(p):return json.loads(p.read_text())
def metrics(folder):
 j=read(folder/'result.json')
 assert len(j['trials'])==144 and j['finite']
 c=read(ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110/robot_contract.json')
 ids=[j['body_names'].index(n) for n in c['feet']]
 z=np.load(folder/'trajectory.npz')
 pos=z['body_pos'][:,:,ids,2]
 quat=z['body_quat'][:,:,ids,:]
 rot=Rotation.from_quat(np.roll(quat,-1,-1).reshape(-1,4)).as_matrix()[:,2,:].reshape(*pos.shape,3)
 h=pos+np.einsum('tnfc,fkc->tnfk',rot,np.array(c['corners'])).min(-1)
 F=np.maximum(z['foot_force'][:,:,:,2],0)
 valid=z['valid'].astype(bool)
 gates=read(ROOT/'validation_artifacts/assembly_261110_mass_v2/gate1_frozen_protocol.json')['gate1A']
 out={}
 for case in dict.fromkeys(r['case'] for r in j['trials']):
  rows=[r for r in j['trials'] if r['case']==case]
  ix=[r['env'] for r in rows]; assert len(ix)==16
  mask=valid[:,ix]
  f=F[:,ix][mask];height=h[:,ix][mask]
  ratio=f[:,0]/np.maximum(.01,f.sum(1))
  both=f.min(1)>1.
  a=np.mean([r['xy_velocity_mae_m_s']+[r['yaw_rate_mae_rad_s']] for r in rows],0)
  if case=='stand':limits=list(gates['stand'].values())
  elif case.startswith('forward'):limits=[gates['straight']['vx_mae_max'],gates['straight']['mean_abs_vy_max'],None]
  elif case.startswith('turn'):limits=[None,None,gates['turn']['wz_mae_max']]
  else:limits=[gates['side']['mean_abs_vx_max'],gates['side']['vy_mae_max'],None]
  out[case]=dict(full=sum(r['survived_full_duration'] for r in rows),mae=a.tolist(),limits=limits,mean_mae_ok=all(v<=b for v,b in zip(a,limits) if b is not None),max_abs_heading_deg=max(abs(r['heading_change_deg']) for r in rows),both_gt1N=float(both.mean()),both_gt1N_left_share40_60=float((both&(ratio>=.4)&(ratio<=.6)).mean()),above5mm_LR=(height>.005).mean(0).tolist(),valid_samples=int(mask.sum()))
 assert len(out)==9
 return out
if __name__=='__main__':
 ref=metrics(S/'v11_gate1_five_seeds/seed42')
 if '--test' in sys.argv:
  print(ref['stand'],ref['forward020']);sys.exit()
 assert read(I/'phase_schedule.json')==read(S/'v11_gate1_five_seeds/seed42/phase_schedule.json')
 current=metrics(I)
 data=dict(v11=ref,v14=read(ROOT/'validation_artifacts/assembly_261110_v14_stand_clear/comparison.json')['v14'],v19=read(ROOT/'validation_artifacts/assembly_261110_v19_phase_gate/comparison.json')['v19'],v20=current)
 for k,p in [('v11',ROOT/'validation_artifacts/assembly_261110_gate1/diagnostic_s2s_probe'),('v20',ME)]:
  rows=read(p/'result.json')['rows']
  assert len(rows)==9
  for r in rows:data[k][r['case']]['mj_seconds']=r['duration_s']
 (E/'comparison.json').write_text(json.dumps(data,indent=2,allow_nan=False))

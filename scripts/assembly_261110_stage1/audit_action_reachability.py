from pathlib import Path
import json,xml.etree.ElementTree as ET,numpy as np,mujoco
from scipy.optimize import differential_evolution
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW')
A=ROOT/'assets/assembly_261110'
C=json.loads((ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110/robot_contract.json').read_text())
nom=C['nominal'];names=nom['joint_names']
r=ET.parse(A/'assembly_261110_30dof_s74x33.urdf').getroot()
mc=ET.SubElement(r,'mujoco');ET.SubElement(mc,'compiler',meshdir=str(A),discardvisual='true',fusestatic='false',balanceinertia='false')
spec=mujoco.MjSpec.from_string(ET.tostring(r,encoding='unicode'))
spec.body('base_link').add_freejoint(name='floating_base')
m=spec.compile();d=mujoco.MjData(m)
adr=np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
d.qpos[:3]=nom['root_pos'];d.qpos[3:7]=nom['root_quat_wxyz'];d.qpos[adr]=nom['joint_pos']
corners=np.array(C['corners']);results=[]
for side,indices in [('left',list(range(6))+[28]),('right',list(range(6,12))+[29])]:
 bid=m.body(side+'_foot_terminal').id
 scales=np.array([.2 if 'hip_pitch' in names[i] else .25 if 'knee_pitch' in names[i] else .15 if 'ankle_pitch' in names[i] else .1 for i in indices])
 foot=0 if side=='left' else 1
 def measure(x):
  d.qpos[adr]=nom['joint_pos'];d.qpos[adr[indices]]+=x*scales
  mujoco.mj_forward(m,d)
  world=corners[foot]@d.xmat[bid].reshape(3,3).T+d.xpos[bid]
  return float(world[:,2].min()),float(np.ptp(world[:,2]))
 def loss(x):
  h,spread=measure(x)
  return -h+10*max(spread-.003,0)
 bounds=[]
 for j,scale in zip(indices,scales):
  lim=m.jnt_range[m.joint(names[j]).id]
  bounds.append((max(-1.,(lim[0]-nom['joint_pos'][j])/scale),min(1.,(lim[1]-nom['joint_pos'][j])/scale)))
 opt=differential_evolution(loss,bounds,seed=42,popsize=12,maxiter=150,tol=1e-7)
 h,spread=measure(opt.x)
 assert all(lo-1e-8<=v<=hi+1e-8 for v,(lo,hi) in zip(opt.x,bounds))
 results.append(dict(side=side,hard_limits_verified=True,max_clearance_found_m=h,sole_vertical_spread_m=spread,joint_names=[names[i] for i in indices],normalized_action=opt.x.tolist(),joint_delta_rad=(opt.x*scales).tolist()))
out={'scope':'Kinematic reachability only; fixed nominal base and opposite leg. No dynamic balance proof. Existing action scales unchanged.','results':results,'method':'differential_evolution seed42; soft penalty for sole corner height spread above3mm'}
p=Path('/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/action_reachability.json')
p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))

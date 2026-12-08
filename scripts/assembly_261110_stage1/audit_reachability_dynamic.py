from pathlib import Path
import sys,json,numpy as np,mujoco,xml.etree.ElementTree as ET
from collections import deque
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW')
sys.path.insert(0,str(ROOT.parent/'Traditional_Balance_Control'))
from tbc.sim import ServoBank
from tbc.config import ActuationParams
P=Path('/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23')
C=json.loads((ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110/robot_contract.json').read_text())
nom=C['nominal'];names=nom['joint_names'];A=ROOT/'assets/assembly_261110'
r=ET.parse(A/'assembly_261110_30dof_s74x33.urdf').getroot()
mc=ET.SubElement(r,'mujoco');ET.SubElement(mc,'compiler',meshdir=str(A),discardvisual='true',fusestatic='false',balanceinertia='false')
spec=mujoco.MjSpec.from_string(ET.tostring(r,encoding='unicode'))
spec.body('base_link').add_freejoint(name='floating_base')
spec.worldbody.add_geom(name='ground',type=mujoco.mjtGeom.mjGEOM_PLANE,size=[0,0,.05],friction=[1,.02,.001],contype=1,conaffinity=2)
m=spec.compile();m.opt.timestep=.001;m.dof_armature[6:]=2e-4;m.dof_damping[6:]=.002;m.dof_frictionloss[6:]=.01
for g in range(m.ngeom):
 if m.geom(g).name!='ground':m.geom_contype[g]=2;m.geom_conaffinity[g]=1
adr=np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
vadr=np.array([m.jnt_dofadr[m.joint(n).id] for n in names])
results=[]
for test in json.loads((P/'action_reachability.json').read_text())['results']:
 d=mujoco.MjData(m);d.qpos[:3]=nom['root_pos'];d.qpos[3:7]=nom['root_quat_wxyz'];d.qpos[adr]=nom['joint_pos']
 target=np.array(nom['joint_pos']);delta=np.zeros(30)
 for n,x in zip(test['joint_names'],test['joint_delta_rad']):delta[names.index(n)]=x
 bank=ServoBank(names,ActuationParams());buf=deque([target.copy() for _ in range(11)],maxlen=11)
 bid=m.body(test['side']+'_foot_terminal').id;foot=0 if test['side']=='left' else 1
 samples=[];first_failure=None
 for tick in range(2000):
  command=target+np.clip((tick-1000)/500,0,1)*delta
  buf.append(command.copy())
  tau=bank.torque(buf[0],d.qpos[adr],d.qvel[vadr])
  d.qfrc_applied[vadr]=tau;mujoco.mj_step(m,d);mujoco.mj_forward(m,d)
  world=np.array(C['corners'][foot])@d.xmat[bid].reshape(3,3).T+d.xpos[bid]
  tilt=np.arccos(np.clip(d.xmat[m.body('base_link').id].reshape(3,3)[2,2],-1,1))
  if first_failure is None and (tilt>.8 or d.qpos[2]<.14):first_failure=(tick+1)*.001
  samples.append([world[:,2].min(),tilt,d.qpos[2],np.abs(tau).max()])
 a=np.array(samples);np.savez_compressed(P/('reachability_dynamic_'+test['side']+'.npz'),samples=a,columns=np.array(['min_sole_z_m','tilt_rad','root_z_m','peak_torque_Nm']))
 results.append({'side':test['side'],'max_sole_height_after_ramp_start_m':float(a[1000:,0].max()),'first_failure_s':first_failure,'tail_sole_height_mean_m':float(a[1800:,0].mean()),'peak_torque_Nm':float(a[:,3].max()),'finite':bool(np.isfinite(a).all())})
out={'scope':'Open-loop one-foot lift diagnostic, not policy evaluation; identical ServoBank/10ms delay; no feedback policy uses sensors so5ms sensor latency not exercised.','results':results}
(P/'action_reachability_dynamic.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))

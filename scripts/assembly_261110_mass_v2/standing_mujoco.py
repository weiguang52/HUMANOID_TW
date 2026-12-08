from pathlib import Path
import json,sys,xml.etree.ElementTree as ET,numpy as np,mujoco
from collections import deque
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_mass_v2';A=ROOT/'assets/assembly_261110_mass_v2';sys.path.insert(0,str(ROOT.parent/'Traditional_Balance_Control'))
from tbc.sim import ServoBank
from tbc.config import ActuationParams
state=json.loads((P/'standing_initial_state.json').read_text());names=state['joint_names'];target=np.array(state['joint_pos'])
r=ET.parse(A/'robot.urdf').getroot();mc=ET.SubElement(r,'mujoco');ET.SubElement(mc,'compiler',meshdir=str(A),discardvisual='true',fusestatic='false',balanceinertia='false')
spec=mujoco.MjSpec.from_string(ET.tostring(r,encoding='unicode'));spec.body('base_link').add_freejoint(name='floating_base');spec.worldbody.add_geom(name='ground',type=mujoco.mjtGeom.mjGEOM_PLANE,size=[0,0,.05],friction=[1,.02,.001],contype=1,conaffinity=2)
m=spec.compile();m.opt.timestep=.001;m.dof_armature[6:]=2e-4;m.dof_damping[6:]=.002;m.dof_frictionloss[6:]=.01
for g in range(m.ngeom):
 if m.geom(g).name!='ground':m.geom_contype[g]=2;m.geom_conaffinity[g]=1
qadr=np.array([m.jnt_qposadr[m.joint(n).id] for n in names]);dadr=np.array([m.jnt_dofadr[m.joint(n).id] for n in names]);d=mujoco.MjData(m);d.qpos[:3]=state['root_pos'];d.qpos[3:7]=state['root_quat_wxyz'];d.qpos[qadr]=target;mujoco.mj_forward(m,d)
initial_min_contact=min([d.contact[i].dist for i in range(d.ncon)],default=0.)
assert initial_min_contact>=-1e-5,initial_min_contact
bank=ServoBank(names,ActuationParams());buf=deque([target.copy() for _ in range(11)],maxlen=11);forces=[];roots=[];qs=[];torques=[]
for tick in range(2000):
 buf.append(target.copy());tau=bank.torque(buf[0],d.qpos[qadr],d.qvel[dadr]);d.qfrc_applied[dadr]=tau;mujoco.mj_step(m,d);fz=0.
 for i in range(d.ncon):
  c=d.contact[i];g1,g2=int(c.geom1),int(c.geom2)
  if 'ground' not in [m.geom(g1).name,m.geom(g2).name]:continue
  other=g2 if m.geom(g1).name=='ground' else g1
  if m.body(int(m.geom_bodyid[other])).name not in ['left_foot_terminal','right_foot_terminal']:continue
  f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);world=c.frame.reshape(3,3).T@f[:3];fz+=abs(world[2])
 forces.append(fz);roots.append(d.qpos[:7].copy());qs.append(d.qpos[qadr].copy());torques.append(tau.copy())
np.savez_compressed(P/'standing_mujoco.npz',foot_fz=np.array(forces),root_state=np.array(roots),joint_pos=np.array(qs),motor_torque=np.array(torques),joint_names=np.array(names),dt=.001)
out={'physics_steps':2000,'ppo_steps':0,'mass_kg':float(m.body_mass.sum()),'weight_N':float(m.body_mass.sum()*9.81),'initial_contact_min_m':float(initial_min_contact),'tail_foot_fz_mean_N':float(np.mean(forces[1000:])),'final_root_z_m':float(roots[-1][2]),'finite':bool(np.isfinite(qs).all()),'scope':'Uncontrolled floating-base hold of common nominal joint targets; record falls instead of changing controller'}
out['joint_torque_metrics']=[{'joint':n,'peak_Nm':float(np.abs(np.array(torques)[:,i]).max()),'tail_mean_abs_Nm':float(np.abs(np.array(torques)[1000:,i]).mean()),'peak_percent_of_leg_cap':float(np.abs(np.array(torques)[:,i]).max()/.6*100)} for i,n in enumerate(names) if i<12 or n in ['Lfoot_joint','Rfoot_joint']]
out['root_height_change_m']=float(roots[-1][2]-state['root_pos'][2])
(P/'robot.xml').write_text(spec.to_xml())
(P/'standing_mujoco.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

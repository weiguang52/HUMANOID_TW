from pathlib import Path
import sys,json,xml.etree.ElementTree as ET
from collections import deque
import numpy as np,mujoco
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0';A=ROOT/'assets/assembly_261110'
sys.path.insert(0,str(ROOT.parent/'Traditional_Balance_Control'))
from tbc.sim import ServoBank
from tbc.config import ActuationParams
r=ET.parse(A/'assembly_261110_30dof_s74x33.urdf').getroot();mc=ET.SubElement(r,'mujoco');ET.SubElement(mc,'compiler',meshdir=str(A),discardvisual='true',fusestatic='false',balanceinertia='false')
m=mujoco.MjModel.from_xml_string(ET.tostring(r,encoding='unicode'));m.opt.timestep=.001;m.opt.gravity[:]=0;m.opt.disableflags|=mujoco.mjtDisableBit.mjDSBL_CONTACT
names=json.loads((A/'contract.json').read_text())['joint_names'];qadr=np.array([m.jnt_qposadr[m.joint(n).id] for n in names]);dadr=np.array([m.jnt_dofadr[m.joint(n).id] for n in names]);m.dof_armature[:]=2e-4;m.dof_damping[:]=.002;m.dof_frictionloss[:]=.01
d=mujoco.MjData(m);mujoco.mj_forward(m,d);bank=ServoBank(names,ActuationParams());buf=deque([np.zeros(30) for _ in range(11)],maxlen=11);rows=[];commands=[]
for tick in range(500):
 target=np.zeros(30)
 if 50<=tick<250:target[names.index('left_wrist_yaw_joint')]=.2
 buf.append(target.copy());q=d.qpos[qadr].copy();v=d.qvel[dadr].copy();tau=bank.torque(buf[0],q,v);d.qfrc_applied[dadr]=tau;mujoco.mj_step(m,d);rows.append((d.qpos[qadr].copy(),d.qvel[dadr].copy(),tau.copy()));commands.append(target)
q,v,tau=map(np.asarray,zip(*rows));np.savez_compressed(P/'servo_step_mujoco.npz',joint_pos=q,joint_vel=v,motor_torque=tau,commands=np.asarray(commands),joint_names=np.asarray(names),dt=.001)
report={'physics_steps':500,'ppo_steps':0,'engine':mujoco.__version__,'fixed_base':True,'gravity_zero':True,'contacts_disabled':True,'mass_kg':float(m.body_mass.sum()),'joint_count':len(names),'finite':bool(np.isfinite(q).all()),'scope':'Same derived URDF, real TBC ServoBank,10ms deque delay; baseline for independent Isaac step comparison'}
(P/'servo_step_mujoco.json').write_text(json.dumps(report,indent=2)+'\n');print(report);assert report['finite']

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

bounds=json.loads((A/'contract.json').read_text())['limits'];results=[];commands=[];amplitudes=[]
initial=np.array([.3 if bounds[n][0]==0 else -.3 if bounds[n][1]==0 else 0. for n in names])
for case,name in enumerate(names):
 d=mujoco.MjData(m);d.qpos[qadr]=initial;mujoco.mj_forward(m,d);bank=ServoBank(names,ActuationParams());buf=deque([initial.copy() for _ in range(11)],maxlen=11);rows=[];cmds=[]
 lo,hi=bounds[name];amplitude=.2 if hi>=.2 else -.2;assert lo<=amplitude<=hi;amplitudes.append(amplitude)
 for tick in range(500):
  target=initial.copy()
  if 50<=tick<250:target[case]+=amplitude
  buf.append(target.copy());tau=bank.torque(buf[0],d.qpos[qadr],d.qvel[dadr]);d.qfrc_applied[dadr]=tau;mujoco.mj_step(m,d)
  rows.append((d.qpos[qadr].copy(),d.qvel[dadr].copy(),tau.copy()));cmds.append(target)
 results.append(np.asarray(rows));commands.append(cmds)
results=np.asarray(results);np.savez_compressed(P/'servo_steps30_interior_mujoco.npz',joint_pos=results[:,:,0,:],joint_vel=results[:,:,1,:],motor_torque=results[:,:,2,:],commands=np.asarray(commands),joint_names=np.asarray(names),amplitudes=np.asarray(amplitudes),dt=.001,initial_joint_pos=initial)
report={'cases':30,'ticks_per_case':500,'physics_steps':15000,'ppo_steps':0,'fixed_base':True,'gravity_zero':True,'contacts_disabled':True,'mass_kg':float(m.body_mass.sum()),'amplitudes_rad':amplitudes,'finite':bool(np.isfinite(results).all())}
(P/'servo_steps30_interior_protocol.json').write_text(json.dumps(report,indent=2)+'\n');print(report);assert report['finite']

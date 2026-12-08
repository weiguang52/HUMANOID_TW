from pathlib import Path
import sys,json,xml.etree.ElementTree as ET,numpy as np,mujoco
from scipy.spatial.transform import Rotation
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW');DEPS=ROOT.parent/'stage0_dependencies'
sys.path.insert(0,str(DEPS/'pin38/cmeel.prefix/lib/python3.11/site-packages'))
import pinocchio as pin
P=ROOT/'validation_artifacts/assembly_261110_mass_v2';src=ROOT/'assets/assembly_261110_mass_v2/robot.urdf'
ref=np.load(ROOT/'validation_artifacts/assembly_261110_stage0/random100_pinocchio_full30.npz')
names=ref['joint_names'].tolist();links=ref['link_names'].tolist();qs=ref['joint_pos']
pm=pin.buildModelFromUrdf(str(src),pin.JointModelFreeFlyer());pd=pm.createData()
r=ET.parse(src).getroot();mc=ET.SubElement(r,'mujoco');ET.SubElement(mc,'compiler',meshdir=str(src.parent),discardvisual='true',fusestatic='false',balanceinertia='false')
spec=mujoco.MjSpec.from_string(ET.tostring(r,encoding='unicode'));spec.body('base_link').add_freejoint(name='floating_base');m=spec.compile();d=mujoco.MjData(m)
adr=np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
outpin=[];outmj=[]
for row in qs:
 q=pin.neutral(pm)
 for n,v in zip(names,row):q[pm.joints[pm.getJointId(n)].idx_q]=v
 pin.forwardKinematics(pm,pd,q);pin.updateFramePlacements(pm,pd)
 outpin.append([pd.oMf[pm.getFrameId(n)].homogeneous.copy() for n in links])
 d.qpos[:]=0;d.qpos[3]=1;d.qpos[adr]=row;mujoco.mj_forward(m,d)
 poses=[]
 for n in links:
  bid=m.body(n).id;T=np.eye(4);T[:3,:3]=d.xmat[bid].reshape(3,3);T[:3,3]=d.xpos[bid];poses.append(T)
 outmj.append(poses)
outpin=np.array(outpin);outmj=np.array(outmj);checks=[]
for name,a,b in [('new_pin_vs_new_mujoco',outpin,outmj),('new_pin_vs_accepted_geometry',outpin,ref['pin_original_30'])]:
 dp=np.linalg.norm(a[...,:3,3]-b[...,:3,3],axis=-1)
 dr=Rotation.from_matrix((a[...,:3,:3].swapaxes(-1,-2)@b[...,:3,:3]).reshape(-1,3,3)).magnitude()
 checks.append({'pair':name,'max_position_m':float(dp.max()),'max_angle_rad':float(dr.max()),'passed':bool(dp.max()<1e-5 and dr.max()<1e-4)})
coms=[]
nom=json.loads((ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110/robot_contract.json').read_text())['nominal']
for label,row,rootpos,rootquat in [('zero',np.zeros(30),[0,0,0],[1,0,0,0]),('bent_standing',nom['joint_pos'],nom['root_pos'],nom['root_quat_wxyz'])]:
 q=pin.neutral(pm);q[:3]=rootpos;q[3:7]=np.array(rootquat)[[1,2,3,0]]
 for n,v in zip(names,row):q[pm.joints[pm.getJointId(n)].idx_q]=v
 pc=pin.centerOfMass(pm,pd,q).copy()
 d.qpos[:3]=rootpos;d.qpos[3:7]=rootquat;d.qpos[adr]=row;mujoco.mj_forward(m,d)
 cm=(d.xipos*m.body_mass[:,None]).sum(0)/m.body_mass.sum()
 assert np.max(abs(pc-cm))<1e-9
 coms.append({'pose':label,'pin_com_world_m':pc.tolist(),'mujoco_com_world_m':cm.tolist()})
np.savez_compressed(P/'random100_cpu_fk.npz',joint_names=np.array(names),link_names=np.array(links),joint_pos=qs,pin=outpin,mujoco=outmj)
report={'ppo_steps':0,'physics_steps':0,'samples':100,'links':31,'checks':checks,'com_checks':coms,'mujoco_mass_kg':float(m.body_mass.sum()),'pin_mass_kg':float(pin.computeTotalMass(pm)),'isaac_pending':True}
(P/'cpu_fk_com_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));assert all(x['passed'] for x in checks)

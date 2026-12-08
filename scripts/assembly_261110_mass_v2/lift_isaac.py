from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import json,numpy as np,torch
import isaaclab.sim as su
from isaaclab.assets import Articulation,ArticulationCfg
from isaaclab.sensors import ContactSensor,ContactSensorCfg
from isaac_servo import AssemblyServoCfg
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_mass_v2';state=json.loads((P/'standing_initial_state.json').read_text());names=state['joint_names']
sim=su.SimulationContext(su.SimulationCfg(dt=.001,device='cuda:0'))
material=su.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,restitution=0.)
su.GroundPlaneCfg(physics_material=material).func('/World/Ground',su.GroundPlaneCfg(physics_material=material))
cfg=ArticulationCfg(prim_path='/World/Robot',spawn=su.UsdFileCfg(usd_path=str(ROOT/'assets/assembly_261110_mass_v2/usd/robot.usd'),activate_contact_sensors=True,articulation_props=su.ArticulationRootPropertiesCfg(fix_root_link=False,enabled_self_collisions=False)),init_state=ArticulationCfg.InitialStateCfg(pos=tuple(state['root_pos']),rot=tuple(state['root_quat_wxyz']),joint_pos=dict(zip(names,state['joint_pos']))),actuators={'servo':AssemblyServoCfg(joint_names_expr=['.*'])})
robot=Articulation(cfg)
from pxr import UsdShade
material.func('/World/RobotMaterial',material)
UsdShade.MaterialBindingAPI.Apply(sim.stage.GetPrimAtPath('/World/Robot')).Bind(UsdShade.Material(sim.stage.GetPrimAtPath('/World/RobotMaterial')),bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
sensor=ContactSensor(ContactSensorCfg(prim_path='/World/Robot/.*_foot_terminal',update_period=.001));sim.reset();assert not robot.is_fixed_base
ids,resolved=robot.find_joints(names,preserve_order=True);assert resolved==names;target=robot.data.default_joint_pos.clone()
root_initial=robot.data.default_root_state.clone()
robot.write_root_pose_to_sim(root_initial[:,:7])
robot.write_root_velocity_to_sim(root_initial[:,7:])
robot.write_joint_state_to_sim(target,robot.data.default_joint_vel.clone())
robot.reset()
robot.update(.001)
initial_actual={'root_pose':robot.data.root_pose_w[0].cpu().tolist(),'joint_pos':robot.data.joint_pos[0,ids].cpu().tolist(),'target':target[0,ids].cpu().tolist()}
assert np.max(np.abs(np.array(initial_actual['joint_pos'])-np.array(state['joint_pos'])))<1e-6
(P/'standing_isaac_written_initial.json').write_text(json.dumps(initial_actual,indent=2)+'\n')

from scipy.spatial.transform import Rotation
import itertools,xml.etree.ElementTree as ET
ref=np.load(P/'lift_reference.npz')
feet=['left_foot_terminal','right_foot_terminal']
bodyids=[robot.body_names.index(n) for n in feet]
urdf=ET.parse(ROOT/'assets/assembly_261110_mass_v2/robot.urdf').getroot()
verts=[]
for n in feet:
 e=urdf.find("link[@name='%s']/collision"%n)
 xyz=np.fromstring(e.find('origin').get('xyz','0 0 0'),sep=' ')
 rpy=np.fromstring(e.find('origin').get('rpy','0 0 0'),sep=' ')
 size=np.fromstring(e.find('geometry/box').get('size'),sep=' ')
 v=np.array(list(itertools.product([-1,1],repeat=3)))*size/2
 verts.append(v@Rotation.from_euler('xyz',rpy).as_matrix().T+xyz)
masses=robot.root_physx_view.get_masses()[0].cpu().numpy()
localcom=robot.root_physx_view.get_coms()[0,:,:3].cpu().numpy()
poses=robot.data.body_pose_w[0].cpu().numpy()
rots=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
worldcom=poses[:,:3]+np.einsum('bij,bj->bi',rots,localcom)
(P/'isaac_runtime_mass_com.json').write_text(json.dumps({'mass_kg':float(masses.sum()),'body_count':len(masses),'initial_com_world_m':(worldcom*masses[:,None]).sum(0).tolist() if False else ((worldcom*masses[:,None]).sum(0)/masses.sum()).tolist(),'ppo_steps':0,'source':'Actual PhysX masses and local COM transformed by measured body poses'},indent=2))
reports=[]
for case in range(2):
 robot.write_root_pose_to_sim(root_initial[:,:7]);robot.write_root_velocity_to_sim(root_initial[:,7:])
 robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),robot.data.default_joint_vel.clone())
 robot.reset();robot.update(.001);sensor.reset()
 roots=[];qs=[];torques=[];heights=[];forces=[]
 for cmd in ref['targets'][case]:
  target[0,ids]=torch.as_tensor(cmd,device=target.device,dtype=target.dtype)
  robot.set_joint_position_target(target);robot.write_data_to_sim();sim.step(render=False);robot.update(.001);sensor.update(.001)
  torques.append(robot.actuators['servo'].applied_effort[0,[robot.actuators['servo'].joint_names.index(n) for n in names]].cpu().numpy().copy())
  roots.append(robot.data.root_pose_w[0].cpu().numpy().copy());qs.append(robot.data.joint_pos[0,ids].cpu().numpy().copy())
  forces.append(sensor.data.net_forces_w[0,:,2].cpu().numpy().copy())
  pose=robot.data.body_pose_w[0,bodyids].cpu().numpy()
  rot=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
  heights.append([float((verts[i]@rot[i].T+pose[i,:3])[:,2].min()) for i in range(2)])
 arrays=dict(root_state=np.array(roots),joint_pos=np.array(qs),motor_torque=np.array(torques),sole_min_z=np.array(heights),foot_fz=np.array(forces),joint_names=np.array(names),dt=.001)
 np.savez_compressed(P/('lift_isaac_'+['left','right'][case]+'.npz'),**arrays)
 tail=arrays['sole_min_z'][-1000:,1-case]
 tilt=Rotation.from_quat(arrays['root_state'][:,[4,5,6,3]]).as_matrix()[:,2,2]
 reports.append({'support':feet[case],'duration_s':6,'swing_sole_tail_mean_m':float(tail.mean()),'swing_sole_tail_min_m':float(tail.min()),'root_final_z_m':float(roots[-1][2]),'root_min_z_m':float(arrays['root_state'][:,2].min()),'max_tilt_deg':float(np.rad2deg(np.arccos(np.clip(tilt,-1,1))).max()),'support_tail_force_N':float(arrays['foot_fz'][-1000:,case].mean()),'swing_tail_force_N':float(arrays['foot_fz'][-1000:,1-case].mean()),'leg_peak_Nm':float(np.abs(arrays['motor_torque'][:,:12]).max()),'joint_torque_metrics':[{'joint':n,'peak_Nm':float(np.abs(arrays['motor_torque'][:,i]).max()),'tail_mean_abs_Nm':float(np.abs(arrays['motor_torque'][-1000:,i]).mean()),'fraction_near_stall_cap':float((np.abs(arrays['motor_torque'][:,i])>=.99*.6).mean())} for i,n in enumerate(names) if i<12 or n in ['Lfoot_joint','Rfoot_joint']]})
(P/'lift_isaac.json').write_text(json.dumps({'ppo_steps':0,'leg_stall_Nm':.6,'sensor_body_names':sensor.body_names,'cases':reports},indent=2))
print('LIFT_RESULTS',reports,flush=True)
su.SimulationContext.clear_instance();sim.stop();app.close(wait_for_replicator=False)

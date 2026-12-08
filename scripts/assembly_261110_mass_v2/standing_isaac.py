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
forces=[];roots=[];qs=[];torques=[]
for tick in range(2000):
 robot.set_joint_position_target(target);robot.write_data_to_sim();sim.step(render=False);robot.update(.001);sensor.update(.001)
 torques.append(robot.actuators['servo'].applied_effort[0,[robot.actuators['servo'].joint_names.index(n) for n in names]].cpu().numpy().copy())
 forces.append(float(sensor.data.net_forces_w[0,:,2].sum()));roots.append(robot.data.root_pose_w[0].cpu().numpy().copy());qs.append(robot.data.joint_pos[0,ids].cpu().numpy().copy())
np.savez_compressed(P/'standing_isaac.npz',foot_fz=np.array(forces),root_state=np.array(roots),joint_pos=np.array(qs),joint_names=np.array(names),dt=.001)
ref=json.loads((P/'standing_mujoco.json').read_text());out={'physics_steps':2000,'ppo_steps':0,'floating_base_verified':not robot.is_fixed_base,'tail_foot_fz_mean_N':float(np.mean(forces[1000:])),'mujoco_tail_foot_fz_mean_N':ref['tail_foot_fz_mean_N'],'weight_N':ref['weight_N'],'final_root_z_m':float(roots[-1][2]),'finite':bool(np.isfinite(qs).all()),'scope':'Actual floating-base nominal hold, same initial state/targets, force sensor on both terminal feet; report actual errors, not policy training'}
out['joint_torque_metrics']=[{'joint':n,'peak_Nm':float(np.abs(np.array(torques)[:,i]).max()),'tail_mean_abs_Nm':float(np.abs(np.array(torques)[1000:,i]).mean()),'peak_percent_of_leg_cap':float(np.abs(np.array(torques)[:,i]).max()/.6*100)} for i,n in enumerate(names) if i<12 or n in ['Lfoot_joint','Rfoot_joint']]
out['root_height_change_m']=float(roots[-1][2]-state['root_pos'][2])
np.save(P/'standing_isaac_torques.npy',np.array(torques))
(P/'standing_comparison.json').write_text(json.dumps(out,indent=2)+'\n');print('STANDING_COMPARISON',out,flush=True)
su.SimulationContext.clear_instance();sim.stop();app.close(wait_for_replicator=False)

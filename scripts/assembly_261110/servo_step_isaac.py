from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import json,numpy as np,torch
import isaaclab.sim as su
from isaaclab.assets import Articulation,ArticulationCfg
from isaac_servo import AssemblyServoCfg
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0';ref=np.load(P/'servo_step_mujoco.npz');names=ref['joint_names'].tolist()
sim=su.SimulationContext(su.SimulationCfg(dt=.001,device='cuda:0'))
cfg=ArticulationCfg(prim_path='/World/Robot',spawn=su.UsdFileCfg(usd_path=str(ROOT/'assets/assembly_261110/usd/robot.usd'),rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=True),articulation_props=su.ArticulationRootPropertiesCfg(fix_root_link=True,enabled_self_collisions=False)),init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,0.),joint_pos={'.*':0.}),actuators={'servo':AssemblyServoCfg(joint_names_expr=['.*'])})
robot=Articulation(cfg);sim.reset();ids,resolved=robot.find_joints(names,preserve_order=True);assert resolved==names;act=robot.actuators['servo'];act_ids=[robot.joint_names.index(n) for n in names];rows=[]
for command in ref['commands']:
 target=torch.zeros_like(robot.data.joint_pos);target[:,ids]=torch.tensor(command,device=sim.device,dtype=torch.float32)
 robot.set_joint_position_target(target);robot.write_data_to_sim();sim.step(render=False);robot.update(.001)
 rows.append((robot.data.joint_pos[0,ids].cpu().numpy().copy(),robot.data.joint_vel[0,ids].cpu().numpy().copy(),act.applied_effort[0,act_ids].cpu().numpy().copy()))
q,v,tau=map(np.asarray,zip(*rows));np.savez_compressed(P/'servo_step_isaac.npz',joint_pos=q,joint_vel=v,motor_torque=tau,commands=ref['commands'],joint_names=np.asarray(names),dt=.001)
def metrics(x,y):return {'rmse':float(np.sqrt(np.mean((x-y)**2))),'max_abs':float(np.max(abs(x-y)))}
r={'physics_steps':500,'ppo_steps':0,'fixed_base':True,'gravity_zero':True,'self_contacts_disabled':True,'finite':bool(np.isfinite(q).all()),'joint_pos_rad':metrics(q,ref['joint_pos']),'joint_vel_rad_s':metrics(v,ref['joint_vel']),'motor_torque_Nm':metrics(tau,ref['motor_torque']),'scope':'Paired500tick left-wrist step/return, same derived geometry/inertia/commands; reports actual errors, not full standing or all-axis acceptance'}
(P/'servo_step_comparison.json').write_text(json.dumps(r,indent=2)+'\n');print('STEP_COMPARISON',r,flush=True)
su.SimulationContext.clear_instance();sim.stop();app.close(wait_for_replicator=False)

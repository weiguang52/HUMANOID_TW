from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import json,numpy as np,torch
import isaaclab.sim as su
from isaaclab.assets import Articulation,ArticulationCfg
from isaac_servo import AssemblyServoCfg
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0';ref=np.load(P/'servo_steps30_interior_mujoco.npz');names=ref['joint_names'].tolist()
sim=su.SimulationContext(su.SimulationCfg(dt=.001,device='cuda:0'))
cfg=ArticulationCfg(prim_path='/World/Robot',spawn=su.UsdFileCfg(usd_path=str(ROOT/'assets/assembly_261110/usd/robot.usd'),rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=True),articulation_props=su.ArticulationRootPropertiesCfg(fix_root_link=True,enabled_self_collisions=False)),init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,0.),joint_pos={'.*':0.}),actuators={'servo':AssemblyServoCfg(joint_names_expr=['.*'])})

robot=Articulation(cfg);sim.reset();ids,resolved=robot.find_joints(names,preserve_order=True);assert resolved==names;assert robot.is_fixed_base
act=robot.actuators['servo'];act_ids=[robot.joint_names.index(n) for n in names];all_rows=[];base_errors=[]
initial_root=robot.data.root_pose_w.clone()
for case,commands in enumerate(ref['commands']):
 zero=torch.zeros_like(robot.data.joint_pos);initial=zero.clone();initial[:,ids]=torch.tensor(ref['initial_joint_pos'],device=sim.device,dtype=torch.float32);robot.write_joint_state_to_sim(initial,zero);robot.reset();act.reset();sim.forward();robot.update(.001);rows=[]
 for command in commands:
  target=torch.zeros_like(zero);target[:,ids]=torch.tensor(command,device=sim.device,dtype=torch.float32)
  robot.set_joint_position_target(target);robot.write_data_to_sim();sim.step(render=False);robot.update(.001)
  rows.append((robot.data.joint_pos[0,ids].cpu().numpy().copy(),robot.data.joint_vel[0,ids].cpu().numpy().copy(),act.applied_effort[0,act_ids].cpu().numpy().copy()))
  base_errors.append(float(torch.max(torch.abs(robot.data.root_pose_w-initial_root))))
 all_rows.append(np.asarray(rows));print('STEP_CASE_COMPLETE',case,names[case],flush=True)
a=np.asarray(all_rows);q=a[:,:,0,:];v=a[:,:,1,:];tau=a[:,:,2,:]
np.savez_compressed(P/'servo_steps30_interior_isaac.npz',joint_pos=q,joint_vel=v,motor_torque=tau,commands=ref['commands'],joint_names=np.asarray(names),dt=.001)
def metrics(x,y):return {'rmse':float(np.sqrt(np.mean((x-y)**2))),'max_abs':float(np.max(abs(x-y)))}
rows=[]
for i,name in enumerate(names):
 rows.append({'stepped_joint':name,'active_joint_pos_rad':metrics(q[i,:,i],ref['joint_pos'][i,:,i]),'all_joint_pos_rad':metrics(q[i],ref['joint_pos'][i]),'all_motor_torque_Nm':metrics(tau[i],ref['motor_torque'][i])})
r={'cases':rows,'physics_steps':15000,'ppo_steps':0,'fixed_base_verified':bool(robot.is_fixed_base),'base_pose_max_change':max(base_errors),'finite':bool(np.isfinite(a).all()),'scope':'Actual all30 single-axis step cases; report differences without assuming cross-engine acceptance'}
(P/'servo_steps30_interior_comparison.json').write_text(json.dumps(r,indent=2)+'\n');print('STEPS30_DONE',r['finite'],r['base_pose_max_change'],flush=True)
su.SimulationContext.clear_instance();sim.stop();app.close(wait_for_replicator=False)

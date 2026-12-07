from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import json,torch,numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation,ArticulationCfg
from isaac_servo import AssemblyServoCfg
from servo_core import stall_torques,servo_torque
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.001,device='cuda:0'))
cfg=ArticulationCfg(prim_path='/World/Robot',spawn=sim_utils.UsdFileCfg(usd_path=str(ROOT/'assets/assembly_261110/usd/robot.usd'),rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True)),init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,1.),joint_pos={'.*':0.}),actuators={'servo':AssemblyServoCfg(joint_names_expr=['.*'])})
robot=Articulation(cfg);sim.reset();a=robot.actuators['servo'];checks={}
checks['stall_by_name']=bool(torch.equal(a._stall,stall_torques(robot.joint_names,device=sim.device)))
checks['armature']=bool(torch.allclose(a.armature,torch.full_like(a.armature,2e-4)))
checks['static_friction']=bool(torch.allclose(a.friction,torch.full_like(a.friction,.01)))
checks['dynamic_friction']=bool(torch.allclose(a.dynamic_friction,torch.full_like(a.dynamic_friction,.01)))
checks['viscous_friction']=bool(torch.allclose(a.viscous_friction,torch.full_like(a.viscous_friction,.002)))
from isaaclab.utils.types import ArticulationActions
q=torch.zeros_like(robot.data.joint_pos);v=torch.zeros_like(q);target=torch.ones_like(q)*.2;a.reset();trace=[]
for tick in range(11):
 action=ArticulationActions(joint_positions=target.clone());tau=a.compute(action,q,v).joint_efforts
 expected=torch.zeros_like(tau) if tick<10 else a._stall.expand_as(tau)
 checks['delay_tick_'+str(tick)]=bool(torch.equal(tau,expected));trace.append(tau.cpu().tolist())
# Read actual PhysX parameters after actuator configuration has been applied.
checks['physx_armature']=bool(torch.allclose(robot.root_physx_view.get_dof_armatures(),torch.full_like(robot.root_physx_view.get_dof_armatures(),2e-4)))
friction=robot.root_physx_view.get_dof_friction_properties()
for k,value in enumerate([.01,.01,.002]):checks['physx_friction_'+str(k)]=bool(torch.allclose(friction[...,k],torch.full_like(friction[...,k],value)))
from servo_core import PhysicsDelay
sensor=PhysicsDelay(.005,.001,1,len(robot.joint_names),device=sim.device)
initial=robot.data.joint_pos.clone();raw=[];sensor_checks=[];a.reset()
for tick in range(20):
 robot.set_joint_position_target(robot.data.default_joint_pos);robot.write_data_to_sim();sim.step(render=False);robot.update(.001)
 sample=robot.data.joint_pos.clone();raw.append(sample)
 observed=sensor.push(sample,initial=initial)
 expected=initial if tick<5 else raw[tick-5]
 sensor_checks.append(bool(torch.equal(observed,expected)))
checks['sensor_delay_5ms']=all(sensor_checks)
checks['finite_physics']=bool(torch.isfinite(robot.data.joint_pos).all())
r={'passed':all(checks.values()),'checks':checks,'joint_names':robot.joint_names,'command_delay_trace':trace,'physics_steps':20,'ppo_steps':0,'scope':'Actual adapter instantiation and torque/delay parameter gate; not cross-engine step response acceptance'}
(P/'isaac_servo_physx_runtime.json').write_text(json.dumps(r,indent=2)+'\n');print('SERVO_RUNTIME',r['passed'],checks,flush=True);assert r['passed']
sim_utils.SimulationContext.clear_instance();sim.stop();app.close(wait_for_replicator=False)

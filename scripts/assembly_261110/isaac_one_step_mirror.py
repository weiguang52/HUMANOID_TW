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

robot=Articulation(cfg);sim.reset();assert robot.is_fixed_base;ids,resolved=robot.find_joints(names,preserve_order=True);assert resolved==names
act=robot.actuators['servo'];act_ids=[robot.joint_names.index(n) for n in names];contract=json.loads((P/'mirror_contract.json').read_text());lookup={r['name']:r for r in contract['joints']};perm=np.array([names.index(lookup[n]['partner']) for n in names]);sign=np.array([lookup[n]['sign'] for n in names]);limits=json.loads((ROOT/'assets/assembly_261110/contract.json').read_text())['limits']
rng=np.random.default_rng(22);base=np.array([.3 if limits[n][0]==0 else -.3 if limits[n][1]==0 else 0. for n in names]);rows=[]
for case in range(16):
 q0=base+rng.uniform(-.05,.05,30);v0=rng.uniform(-.2,.2,30);target=q0+rng.uniform(-.1,.1,30);outputs=[]
 for mirrored in [False,True]:
  qn=sign*q0[perm] if mirrored else q0;vn=sign*v0[perm] if mirrored else v0;tn=sign*target[perm] if mirrored else target
  assert all(limits[n][0]<=x<=limits[n][1] for n,x in zip(names,tn))
  q=torch.zeros_like(robot.data.joint_pos);v=torch.zeros_like(q);t=torch.zeros_like(q)
  q[:,ids]=torch.tensor(qn,device=sim.device,dtype=torch.float32);v[:,ids]=torch.tensor(vn,device=sim.device,dtype=torch.float32);t[:,ids]=torch.tensor(tn,device=sim.device,dtype=torch.float32)
  robot.write_joint_state_to_sim(q,v);robot.reset();act.reset();sim.forward();robot.update(.001)
  act._command_delay.push(t,initial=t) # Explicit constant-command prehistory, no skipped physical trajectory claimed.
  robot.set_joint_position_target(t);robot.write_data_to_sim();sim.step(render=False);robot.update(.001)
  outputs.append((robot.data.joint_pos[0,ids].cpu().numpy().copy(),robot.data.joint_vel[0,ids].cpu().numpy().copy(),act.applied_effort[0,act_ids].cpu().numpy().copy()))
 a,b=outputs;rows.append({'case':case,'q_error_rad':float(np.max(abs(b[0]-sign*a[0][perm]))),'v_error_rad_s':float(np.max(abs(b[1]-sign*a[1][perm]))),'torque_error_Nm':float(np.max(abs(b[2]-sign*a[2][perm])))})
r={'cases':rows,'physics_steps':32,'fixed_base':True,'gravity_disabled':True,'no_ground':True,'self_contacts_disabled':True,'constant_command_prehistory_s':.010,'preserved_geometry_axis_residual_rad':contract['max_axis_reflection_error_rad'],'ppo_steps':0,'scope':'Actual one-step paired mirror diagnostic; reports preserved-geometry asymmetry rather than asserting exact dynamic equivariance'}
(P/'isaac_one_step_mirror.json').write_text(json.dumps(r,indent=2)+'\n');print('MIRROR_DONE',max(x['q_error_rad'] for x in rows),max(x['v_error_rad_s'] for x in rows),flush=True)
su.SimulationContext.clear_instance();sim.stop();app.close(wait_for_replicator=False)

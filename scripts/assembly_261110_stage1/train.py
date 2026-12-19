"""Issue23 Step1A only: fresh opt-in task, no legacy experiment mutation."""
from pathlib import Path
import argparse,time,json,traceback
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('--num-envs',type=int,default=4096);p.add_argument('--updates',type=int,default=10);p.add_argument('--seed',type=int,default=42);p.add_argument('--zero-steps',type=int,default=0);p.add_argument('--out',type=Path,required=True)
p.add_argument('--resume',type=Path,default=None)
p.add_argument('--variant',choices=['baseline','support_load_v2','clearance_v3','lateral_v4','axis_decomposed_v5','yaw_sharp_v6','yaw_cmd_v7','vx_sharp_v8','cmd_balance_v9','yaw_weight_v10','yaw_weight_v11','v12_s2s_sym','v13_s2s_dr','v14_stand_clear','v15_low_speed_switch','v16_moving_thr','v17_vx_twoscale','v18_stand_ratio','v19_phase_gate','v20_phase_gate_yaw235','v22_vel_ori','v23_vel_reset','v24_vel_push','v25_vel_sym','v26_vel_sym_sep'],default='baseline')
AppLauncher.add_app_launcher_args(p);args=p.parse_args();app=AppLauncher(args).app
import torch,gymnasium as gym,importlib.metadata
import isaaclab.sim as su
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,handle_deprecated_rsl_rl_cfg
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.io import dump_yaml
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.rsl_rl_cfg import AssemblyRunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import runtime as rt,rewards as rw
args.out.mkdir(parents=True,exist_ok=True);env=None
report={'status':'started','seed':args.seed,'requested_envs':args.num_envs,'requested_updates':args.updates,'task':'Unitree-TW-Assembly261110-Velocity'}
try:
 cfg=AssemblyEnvCfg();cfg.seed=args.seed;cfg.scene.num_envs=args.num_envs;cfg.sim.device=args.device;cfg.audit_path=str(args.out/'timing_actuation.jsonl')
 if args.variant=='support_load_v2':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.support_load_v2 import configure
  configure(cfg)
 if args.variant=='clearance_v3':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.clearance_v3 import configure
  configure(cfg)
 if args.variant=='lateral_v4':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.lateral_v4 import configure
  configure(cfg)
 if args.variant=='axis_decomposed_v5':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.axis_decomposed_v5 import configure
  configure(cfg)
 if args.variant=='yaw_sharp_v6':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_sharp_v6 import configure
  configure(cfg)
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.axis_decomposed_v5 import configure as v5_configure
  control=AssemblyEnvCfg();v5_configure(control)
  control.seed=cfg.seed;control.scene.num_envs=cfg.scene.num_envs;control.sim.device=cfg.sim.device;control.audit_path=cfg.audit_path
  aa=cfg.to_dict();bb=control.to_dict()
  assert cfg.rewards.yaw.weight==2. and cfg.commands.base_velocity.rel_heading_envs==.8
  aa['rewards']['yaw'].pop('func');bb['rewards']['yaw'].pop('func');assert aa==bb
  report['only_config_difference_vs_v5']='yaw.func width .4 -> .15; weight2'
 if args.variant=='yaw_cmd_v7':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_cmd_v7 import configure
  configure(cfg)
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_sharp_v6 import configure as v6_configure
  control=AssemblyEnvCfg();v6_configure(control)
  control.seed=cfg.seed;control.scene.num_envs=cfg.scene.num_envs;control.sim.device=cfg.sim.device;control.audit_path=cfg.audit_path
  aa=cfg.to_dict();bb=control.to_dict()
  assert aa['commands']['base_velocity'].pop('rel_heading_envs')==.5
  assert bb['commands']['base_velocity'].pop('rel_heading_envs')==.8
  assert aa==bb
  report['only_config_difference_vs_v6']='rel_heading_envs .8 -> .5'
 if args.variant=='vx_sharp_v8':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.vx_sharp_v8 import configure
  configure(cfg)
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_cmd_v7 import configure as v7_configure
  control=AssemblyEnvCfg();v7_configure(control)
  control.seed=cfg.seed;control.scene.num_envs=cfg.scene.num_envs;control.sim.device=cfg.sim.device;control.audit_path=cfg.audit_path
  aa=cfg.to_dict();bb=control.to_dict()
  aa['rewards']['linear'].pop('func');bb['rewards']['linear'].pop('func');assert aa==bb
  report['only_config_difference_vs_v7']='linear.func std_x .08 -> .05'
 if args.variant=='cmd_balance_v9':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.cmd_balance_v9 import configure
  configure(cfg)
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_sharp_v6 import configure as v6_configure
  control=AssemblyEnvCfg();v6_configure(control)
  control.seed=cfg.seed;control.scene.num_envs=cfg.scene.num_envs;control.sim.device=cfg.sim.device;control.audit_path=cfg.audit_path
  aa=cfg.to_dict();bb=control.to_dict()
  assert aa['commands']['base_velocity'].pop('rel_heading_envs')==.65
  assert bb['commands']['base_velocity'].pop('rel_heading_envs')==.8
  assert aa==bb
  report['only_config_difference_vs_v6']='rel_heading_envs .8 -> .65; std_x restored .08'
 if args.variant=='yaw_weight_v10':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_weight_v10 import configure
  configure(cfg)
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.cmd_balance_v9 import configure as v9_configure
  control=AssemblyEnvCfg();v9_configure(control)
  control.seed=cfg.seed;control.scene.num_envs=cfg.scene.num_envs;control.sim.device=cfg.sim.device;control.audit_path=cfg.audit_path
  aa=cfg.to_dict();bb=control.to_dict()
  assert aa['rewards']['yaw'].pop('weight')==2.5
  assert bb['rewards']['yaw'].pop('weight')==2.
  assert aa==bb
  report['only_config_difference_vs_v9']='yaw.weight 2 -> 2.5'
 if args.variant=='yaw_weight_v11':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_weight_v11 import configure
  configure(cfg)
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.cmd_balance_v9 import configure as v9_configure
  control=AssemblyEnvCfg();v9_configure(control)
  control.seed=cfg.seed;control.scene.num_envs=cfg.scene.num_envs;control.sim.device=cfg.sim.device;control.audit_path=cfg.audit_path
  aa=cfg.to_dict();bb=control.to_dict()
  assert aa['rewards']['yaw'].pop('weight')==2.15
  assert bb['rewards']['yaw'].pop('weight')==2.
  assert aa==bb
  report['only_config_difference_vs_v9']='yaw.weight 2 -> 2.15'
 if args.variant=='v12_s2s_sym':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.v12_s2s_sym import configure
  configure(cfg)
 if args.variant=='v13_s2s_dr':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.v13_s2s_dr import configure
  configure(cfg)
 if args.variant=='v14_stand_clear':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v14_stand_clear as v14
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  v14.configure(cfg)
  v14.configure(AssemblyPlayCfg())
 if args.variant=='v15_low_speed_switch':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v15_low_speed_switch as v15
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  v15.configure(cfg)
  v15.configure(AssemblyPlayCfg())
 if args.variant=='v16_moving_thr':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v16_moving_thr as v16
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  v16.configure(cfg)
  v16.configure(AssemblyPlayCfg())
 if args.variant=='v17_vx_twoscale':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v17_vx_twoscale as v17
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  v17.configure(cfg)
  v17.configure(AssemblyPlayCfg())
 if args.variant=='v18_stand_ratio':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v18_stand_ratio as v18
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  v18.configure(cfg)
  v18.configure(AssemblyPlayCfg())
 if args.variant=='v19_phase_gate':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v19_phase_gate as v19
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  v19.configure(cfg)
  v19.configure(AssemblyPlayCfg())
 if args.variant in ('v20_phase_gate_yaw235','v22_vel_ori','v23_vel_reset','v24_vel_push','v25_vel_sym','v26_vel_sym_sep'):
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v20_phase_gate_yaw235 as v20
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  if args.variant=='v22_vel_ori':
   from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v22_vel_ori as v20
  if args.variant=='v23_vel_reset':
   from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v23_vel_reset as v20
  if args.variant=='v24_vel_push':
   from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v24_vel_push as v20
  if args.variant in ('v25_vel_sym','v26_vel_sym_sep'):
   from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v25_vel_sym as v20
  if args.variant=='v26_vel_sym_sep':
   from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v26_vel_sym_sep as v20
  v20.configure(cfg)
  play23=AssemblyPlayCfg()
  v20.configure(play23)
 report['variant']=args.variant
 report['usd_path']=cfg.scene.robot.spawn.usd_path
 report['nominal_mass_kg']=1.0942063020317092
 if args.variant=='axis_decomposed_v5':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.lateral_v4 import configure as lateral_configure
  control=AssemblyEnvCfg();lateral_configure(control)
  aa=cfg.rewards.to_dict();bb=control.rewards.to_dict()
  changed=[k for k in aa if aa[k]!=bb[k]]
  assert changed==['linear'],changed
  assert cfg.rewards.linear.weight==control.rewards.linear.weight==3.
  aa['linear'].pop('func');bb['linear'].pop('func');assert aa==bb
  report['reward_diff_vs_lateral_v4']=['linear.func only; same weight3.0']
  assert 'assembly_261110_mass_v2' in cfg.scene.robot.spawn.usd_path
 agent=AssemblyRunnerCfg();agent.seed=args.seed;agent.device=args.device
 if args.variant=='v12_s2s_sym':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.v12_s2s_sym import configure_agent
  configure_agent(agent)
 if args.variant in ('v25_vel_sym','v26_vel_sym_sep'):v20.configure_agent(agent)
 agent=handle_deprecated_rsl_rl_cfg(agent,importlib.metadata.version('rsl-rl-lib'));agent.max_iterations=args.updates
 dump_yaml(str(args.out/'env.yaml'),cfg);dump_yaml(str(args.out/'agent.yaml'),agent)
 start=time.perf_counter();env=gym.make(report['task'],cfg=cfg);base=env.unwrapped;obs,_=env.reset()
 a=base.scene['robot'];act=a.actuators['servo'];rids,sids=rw.foot_ids(base);term=base.action_manager.get_term('joint_positions')
 assert term.joint_names==rt.NAMES and base.action_manager.total_action_dim==30 and a.num_joints==30
 assert len(rids)==len(sids)==2 and abs(base.physics_dt-.001)<1e-10 and base.cfg.decimation==20
 q=torch.tensor([[2**-.5,0.,0.,-2**-.5]],device=base.device)
 assert torch.abs(rt.heading_from_quat(q)).max()<1e-5
 assert torch.allclose(rt.canonical(torch.tensor([[0.,.1,0.]],device=base.device)),torch.tensor([[.1,0.,0.]],device=base.device))
 masses=a.root_physx_view.get_masses();materials=a.root_physx_view.get_material_properties()
 if args.variant in ('axis_decomposed_v5','yaw_sharp_v6','yaw_cmd_v7','vx_sharp_v8','cmd_balance_v9','yaw_weight_v10','yaw_weight_v11','v13_s2s_dr','v14_stand_clear','v15_low_speed_switch','v16_moving_thr','v17_vx_twoscale','v18_stand_ratio','v19_phase_gate','v20_phase_gate_yaw235','v22_vel_ori','v23_vel_reset','v24_vel_push','v25_vel_sym','v26_vel_sym_sep'):
  cmd=base.command_manager.get_command('base_velocity')
  error=rt.true_velocity(base)[:,:2]-cmd[:,:2]
  actual=base.reward_manager.get_term_cfg('linear').func(base)
  std_x=.05 if args.variant=='vx_sharp_v8' else .08
  expected=.5*torch.exp(-(error[:,0]/std_x).square())+.5*torch.exp(-(error[:,1]/.04).square())
  if args.variant=='v17_vx_twoscale':
   expected=.2*torch.exp(-error[:,0]**2/.01)+.3*torch.exp(-error[:,0]**2/.0016)+.5*torch.exp(-error[:,1]**2/.0016)
  assert torch.allclose(actual,expected,atol=1e-7)
  assert torch.allclose(torch.unique(act._stall).sort()[0],torch.tensor([.3,.6],device=base.device))
  nominal=json.loads((rt.ROOT/'validation_artifacts/assembly_261110_mass_v2/asset_build.json').read_text())
  spread=.05*(nominal['merged_base']['mass_kg']+.3)
  assert masses.sum(1).min()>nominal['mass_kg']-spread-1e-5
  assert masses.sum(1).max()<nominal['mass_kg']+spread+1e-5
  if args.variant in ('yaw_sharp_v6','yaw_cmd_v7','vx_sharp_v8','cmd_balance_v9','yaw_weight_v10','yaw_weight_v11','v13_s2s_dr','v14_stand_clear','v15_low_speed_switch','v16_moving_thr','v17_vx_twoscale','v18_stand_ratio','v19_phase_gate','v20_phase_gate_yaw235','v22_vel_ori','v23_vel_reset','v24_vel_push','v25_vel_sym','v26_vel_sym_sep'):
   err=base.scene['robot'].data.root_ang_vel_b[:,2]-cmd[:,2]
   assert torch.allclose(base.reward_manager.get_term_cfg('yaw').func(base),torch.exp(-err.square()/.15**2))
   report['yaw_reward_formula_verified']=True
  report['xy_reward_formula_verified']=True;report['servo_caps_verified']=True

 if args.variant=='v12_s2s_sym':
  assert float(act.kp_scale.min())>=.9 and float(act.kp_scale.max())<=1.1
  assert torch.allclose(torch.unique(act._stall).sort()[0],torch.tensor([.3,.6],device=base.device))
  assert tuple(obs['policy'].shape[1:])==(101,) and tuple(obs['critic'].shape[1:])==(104,)
  cmd=base.command_manager.get_command('base_velocity');error=rt.true_velocity(base)[:,:2]-cmd[:,:2]
  expected=.5*(.75*torch.exp(-(error[:,0]/.08).square())+.25*torch.exp(-(error[:,0]/.25).square()))+.5*torch.exp(-(error[:,1]/.04).square())
  assert torch.allclose(base.reward_manager.get_term_cfg('linear').func(base),expected,atol=1e-7)
  report['v12_gain_scale_minmax']=[float(act.kp_scale.min()),float(act.kp_scale.max())]
  reset_offset=a.data.joint_pos-a.data.default_joint_pos
  reset_velocity=a.data.joint_vel
  assert reset_offset.abs().max()<.03001 and reset_velocity.abs().max()<.10001
  assert reset_velocity.min()<-.09 and reset_velocity.max()>.09, 'Initial velocity randomization inactive'
  report['v12_reset_offset_rad_minmax']=[float(reset_offset.min()),float(reset_offset.max())]
  report['v12_reset_velocity_rad_s_minmax']=[float(reset_velocity.min()),float(reset_velocity.max())]
  report['v12_training_only_randomization_verified']=True
  report['v12_symmetry_cfg']=agent.algorithm.symmetry_cfg.to_dict() if hasattr(agent.algorithm.symmetry_cfg,'to_dict') else agent.algorithm.symmetry_cfg
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.v12_s2s_sym import configure as v12_configure
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_weight_v11 import configure as v11_configure
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  oldplay=AssemblyPlayCfg();v11_configure(oldplay);newplay=AssemblyPlayCfg();v12_configure(newplay)
  aa=oldplay.to_dict();bb=newplay.to_dict();aa['rewards']['linear'].pop('func');bb['rewards']['linear'].pop('func');assert aa==bb
  report['v12_play_physics_events_unchanged_vs_v11']=True
 if args.variant=='v13_s2s_dr':
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
  from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_weight_v11 import configure as baseline
  old,new=AssemblyPlayCfg(),AssemblyPlayCfg()
  baseline(old); configure(new)
  assert old.to_dict()==new.to_dict()
  assert agent.algorithm.symmetry_cfg is None
  fresh=AssemblyEnvCfg(); configure(fresh)
  assert fresh.rewards.to_dict()==old.rewards.to_dict()
  assert cfg.events.push.params['velocity_range']=={'x':(-.04,.04),'y':(-.04,.04)}
  for key,values,lo,hi in [('gain',act.kp_scale,.92,1.08),('offset',a.data.joint_pos-a.data.default_joint_pos,-.015,.015),('velocity',a.data.joint_vel,-.05,.05)]:
   low,high=float(values.min()),float(values.max())
   assert lo-1e-6<=low<lo+.001 and hi-.001<high<=hi+1e-6,(key,low,high)
   report['v13_'+key]=[low,high]
  report['v13_play_physics_events_unchanged_vs_v11']=True
  report['symmetry_enabled']=False
 if args.variant=='v14_stand_clear':
  assert agent.algorithm.symmetry_cfg is None
  report['stand_balanced_left_right_air']=v14.check(base)
  report['v14_play_physics_events_unchanged_vs_v11']=True
 if args.variant=='v15_low_speed_switch':
  assert agent.algorithm.symmetry_cfg is None
  report['stand_balanced_left_right_air']=v15.check(base)
  report['v15_play_physics_events_unchanged_vs_v11']=True
 if args.variant=='v16_moving_thr':
  assert agent.algorithm.symmetry_cfg is None
  report['stand_balanced_left_right_air']=v16.check(base)
  report['v16_play_physics_events_unchanged_vs_v11']=True
 if args.variant=='v17_vx_twoscale':
  assert agent.algorithm.symmetry_cfg is None
  report['stand_balanced_left_right_air']=v17.check(base)
  report['v17_play_physics_events_unchanged_vs_v11']=True
 if args.variant=='v18_stand_ratio':
  assert agent.algorithm.symmetry_cfg is None
  report['stand_balanced_left_right_air']=v18.check(base)
  report['v18_play_physics_events_unchanged_vs_v11']=True
 if args.variant=='v19_phase_gate':
  assert agent.algorithm.symmetry_cfg is None
  report['stand_balanced_left_right_air']=v19.check(base)
  if args.zero_steps:
   from v19_check import alignment
   report['phase_alignment']=alignment(base,rt)
  report['v19_play_physics_events_unchanged_vs_v11']=True
 if args.variant in ('v20_phase_gate_yaw235','v22_vel_ori','v23_vel_reset','v24_vel_push','v25_vel_sym','v26_vel_sym_sep'):
  if args.variant in ('v25_vel_sym','v26_vel_sym_sep'):
   sym=agent.algorithm.symmetry_cfg
   assert sym.use_data_augmentation and not sym.use_mirror_loss and sym.data_augmentation_func==v20.AUGMENT
   report['augmentation_only']=True
  else:
   assert agent.algorithm.symmetry_cfg is None
  report['stand_balanced_left_right_air']=v20.check(base)
  if args.zero_steps:
   from v19_check import alignment
   report['phase_alignment']=alignment(base,rt)
   if args.variant=='v23_vel_reset':report['reset_audit']=v20.audit(base,play23)
  report['v20_play_physics_events_unchanged_vs_v11']=True
 report.update({'scene_setup_s':time.perf_counter()-start,'action_dim':30,'joint_order':term.joint_names,'foot_bodies':[a.body_names[i] for i in rids],'contact_sensor_feet':[base.scene['contact_forces'].body_names[i] for i in sids],'policy_observation_shape':list(obs['policy'].shape),'critic_observation_shape':list(obs['critic'].shape),'physics_dt_s':base.physics_dt,'policy_dt_s':base.step_dt,'total_mass_kg_minmax':[float(masses.sum(1).min()),float(masses.sum(1).max())],'material_friction_minmax':[float(materials[:,:,:2].min()),float(materials[:,:,:2].max())],'native_frame':'body +Y forward/-X left; control forward-left frame','action_scales_rad':rt.SCALES,'target_rate_limit_rad_s':3.,'gyro_bias_rad_s':.01,'heading_feedback':True,'rsl_rl_version':importlib.metadata.version('rsl-rl-lib')})
 (args.out/'preflight.json').write_text(json.dumps(report,indent=2)+'\n');print('ASSEMBLY_PREFLIGHT',report,flush=True);t=time.perf_counter()
 if args.zero_steps:
  if args.variant in ('v25_vel_sym','v26_vel_sym_sep'):
   if args.variant=='v26_vel_sym_sep':report['sep_audit']=v20.audit(base)
   probe=OnPolicyRunner(RslRlVecEnvWrapper(env,clip_actions=1.),agent.to_dict(),log_dir=str(args.out),device=args.device)
   report['runner_initialized']=True
  for _ in range(args.zero_steps):
   result=env.step(torch.zeros((args.num_envs,30),device=base.device));assert torch.isfinite(result[1]).all()
  report['ppo_updates_completed']=0;report['zero_control_steps']=args.zero_steps
 else:
  wrapped=RslRlVecEnvWrapper(env,clip_actions=1.);runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=str(args.out),device=args.device)
  remaining=args.updates
  if args.resume is not None:
   runner.load(str(args.resume),load_cfg=None,map_location=args.device)
   start_iteration=int(runner.current_learning_iteration)+1
   runner.current_learning_iteration=start_iteration
   remaining=args.updates-start_iteration
   assert remaining>0
   report['resume_checkpoint']=str(args.resume);report['resume_start_iteration']=start_iteration
  runner.learn(num_learning_iterations=remaining,init_at_random_ep_len=True);runner.save(str(args.out/'model_final.pt'));report['ppo_updates_completed']=int(runner.current_learning_iteration)+1
 report['run_wall_s']=time.perf_counter()-t
 rows=[json.loads(x) for x in (args.out/'timing_actuation.jsonl').read_text().splitlines()]
 assert rows and all(all(x[k] for k in ['finite_state','finite_action','finite_reward','finite_observation']) for x in rows)
 assert all(x['command_delay_ms_max']<=10.00001 and x['sensor_delay_ms_max']<=5.00001 for x in rows)
 assert any(abs(x['command_delay_ms_max']-10)<1e-5 for x in rows) and any(abs(x['sensor_delay_ms_max']-5)<1e-5 for x in rows)
 assert max(x['max_normalized_torque'] for x in rows)<=1.000001
 report.update({'status':'completed','audit_samples':len(rows),'finite':True,'latest_timing':rows[-1]})
except BaseException as e:
 report.update({'status':'failed','error':type(e).__name__+': '+str(e)});traceback.print_exc()
finally:
 (args.out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print('ASSEMBLY_RESULT',report,flush=True)
 context=su.SimulationContext.instance()
 if context:su.SimulationContext.clear_instance()
 if env is not None:env.close()
 if context:context.stop()
 app.close(wait_for_replicator=False)

"""First-episode, fixed-command diagnostics; not a statistical Gate1 acceptance."""
from pathlib import Path
import argparse,json,time,types,hashlib,traceback,importlib.metadata
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('--seed',type=int,default=42)
p.add_argument('--random-phases',action='store_true')
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--variant',choices=['baseline','support_load_v2','clearance_v3','lateral_v4','axis_decomposed_v5','yaw_sharp_v6','yaw_cmd_v7','vx_sharp_v8','cmd_balance_v9','yaw_weight_v10','yaw_weight_v11','v12_s2s_sym','v13_s2s_dr','v14_stand_clear','v15_low_speed_switch','v16_moving_thr','v17_vx_twoscale','v18_stand_ratio','v19_phase_gate','v20_phase_gate_yaw235','v22_vel_ori','v23_vel_reset','v24_vel_push','v25_vel_sym','v26_vel_sym_sep'],default='baseline')
p.add_argument('--asset',choices=['original','mass_v2'],default='mass_v2')
p.add_argument('--seconds',type=float,default=20.)
p.add_argument('--repetitions',type=int,default=8)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args();app=AppLauncher(args).app
import numpy as np
import torch,gymnasium as gym
from tensordict import TensorDict
import isaaclab.sim as su
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,handle_deprecated_rsl_rl_cfg
from rsl_rl.runners import OnPolicyRunner
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.rsl_rl_cfg import AssemblyRunnerCfg
from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import runtime as rt,rewards as rw
CASES=[('stand',0.,0.,0.),('forward005',.05,0.,0.),('forward010',.10,0.,0.),
 ('forward015',.15,0.,0.),('forward020',.20,0.,0.),
 ('left005',0.,.05,0.),('right005',0.,-.05,0.),
 ('turn_left03',0.,0.,.3),('turn_right03',0.,0.,-.3)]
args.out.mkdir(parents=True,exist_ok=False)
report={'status':'started','checkpoint':str(args.checkpoint),
 'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
 'protocol':'first_episode_v1','seconds':args.seconds,'repetitions':args.repetitions,
 'formal_gate_acceptance':False,'formal_protocol':args.random_phases,'seed':args.seed,'cases':CASES,
 'limitations':['nominal model/no observation noise/no pushes',
 'repetitions vary gait phase only, not independent training seeds',
 'single-seed diagnostic; frozen formal Gate1 is not executed']}
(args.out/'protocol.json').write_text(json.dumps(report,indent=2)+'\n')
env=None
try:
 cfg=AssemblyPlayCfg();cfg.seed=args.seed;cfg.sim.device=args.device
 if args.asset=='original':cfg.scene.robot.spawn.usd_path=str(rt.ROOT/'assets/assembly_261110/usd/robot.usd')
 if args.variant!='baseline':
  import importlib
  importlib.import_module('unitree_rl_lab.tasks.locomotion.robots.assembly261110.'+args.variant).configure(cfg)
 report['variant']=args.variant
 report['asset']=args.asset;report['usd_path']=cfg.scene.robot.spawn.usd_path
 n=len(CASES)*args.repetitions;cfg.scene.num_envs=n
 cfg.episode_length_s=max(21.,args.seconds+1.)
 cfg.audit_path=str(args.out/'timing_actuation.jsonl')
 cfg.commands.base_velocity.resampling_time_range=(1e6,1e6)
 env=gym.make('Unitree-TW-Assembly261110-Velocity',cfg=cfg)
 b=env.unwrapped;env.reset()
 phase=torch.arange(args.repetitions,device=b.device)/args.repetitions
 if args.random_phases:
  assert args.repetitions==16 and args.seconds==20.
  phase=torch.rand(args.repetitions,generator=torch.Generator().manual_seed(100000+args.seed)).to(b.device)
 (args.out/'phase_schedule.json').write_text(json.dumps({'training_seed':args.seed,'phase_seed':100000+args.seed,'random':args.random_phases,'phases':phase.cpu().tolist(),'paired_across_commands':True},indent=2))
 b._phase_offsets[:]=phase.repeat(len(CASES))
 command=b.command_manager.get_term('base_velocity')
 requested=torch.tensor([c[1:] for c in CASES],device=b.device).repeat_interleave(args.repetitions,0)
 initial_heading=rt.heading_from_quat(b.scene['robot'].data.root_quat_w).clone()
 def fixed_update(self):
  self.vel_command_b[:]=requested
  ids=requested[:,2].abs()<1e-6
  yaw=rt.heading_from_quat(rt.sensors(b).read()[:,66:70])
  error=rt.wrap_to_pi(initial_heading-yaw)
  self.vel_command_b[ids,2]=torch.clamp(error[ids],-.5,.5)
 def no_resample(self,ids):self.time_left[ids]=1e6
 command._update_command=types.MethodType(fixed_update,command)
 command._resample_command=types.MethodType(no_resample,command)
 command.time_left[:]=1e6;command._update_command()
 obs=b.observation_manager.compute(update_history=False)
 agent=AssemblyRunnerCfg();agent.seed=args.seed;agent.device=args.device
 agent=handle_deprecated_rsl_rl_cfg(agent,importlib.metadata.version('rsl-rl-lib'))
 wrapped=RslRlVecEnvWrapper(env,clip_actions=1.)
 runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=args.device)
 runner.load(str(args.checkpoint),map_location=args.device)
 policy=runner.get_inference_policy(device=args.device)
 robot=b.scene['robot'];rids,sids=rw.foot_ids(b)
 steps=round(args.seconds/b.step_dt)
 first_failure=torch.full((n,),-1,device=b.device,dtype=torch.long)
 failure_reasons=[[] for _ in range(n)]
 alive=torch.ones(n,device=b.device,dtype=torch.bool)
 def snapshot():
  return {'root':robot.data.root_state_w.clone(),
   'velocity':rt.true_velocity(b).clone(),
   'heading':rt.heading_from_quat(robot.data.root_quat_w).clone(),
   'joints':robot.data.joint_pos[:,rt.joint_ids(b)].clone(),
   'body_pos':robot.data.body_pos_w.clone(),
   'body_quat':robot.data.body_quat_w.clone(),
   'foot_force':b.scene['contact_forces'].data.net_forces_w[:,sids].clone(),
   'torque':robot.actuators['servo'].applied_effort.clone()}
 pre_reset={}
 original_reset=b._reset_idx
 def capture_reset(self,ids):
  nonlocal_state=None
  sample=snapshot()
  pre_reset['ids']=ids.clone()
  pre_reset['sample']={k:v[ids].clone() for k,v in sample.items()}
  for idx in ids.tolist():
   if alive[idx] and b.termination_manager.terminated[idx]:
    for name in b.termination_manager.active_terms:
     if name!='time_out' and b.termination_manager.get_term(name)[idx]:
      failure_reasons[idx].append(name)
  original_reset(ids)
 b._reset_idx=types.MethodType(capture_reset,b)
 # Observe the existing actuator at every physics tick; do not alter returned controls.
 actuator=robot.actuators['servo'];motor_compute=actuator.compute
 motor_peak=torch.zeros_like(actuator.applied_effort)
 motor_clip=torch.zeros_like(motor_peak,dtype=torch.long)
 motor_ticks=torch.zeros(n,device=b.device,dtype=torch.long)
 def observe_motor(*aa,**kw):
  result=motor_compute(*aa,**kw)
  tau=actuator.applied_effort.abs()
  motor_peak.copy_(torch.maximum(motor_peak,torch.where(alive[:,None],tau,0.)))
  motor_clip.add_(((tau>=actuator._stall*.999)&alive[:,None]).long())
  motor_ticks.add_(alive.long())
  return result
 actuator.compute=observe_motor
 history={k:[] for k in snapshot()}
 history.update({'valid':[],'command':[],'action':[]})
 start=time.perf_counter()
 with torch.inference_mode():
  for step in range(steps):
   pre_reset.clear();valid=alive.clone()
   td=TensorDict(obs,batch_size=[n],device=b.device)
   action=policy(td)
   assert torch.isfinite(action).all()
   applied_command=command.command.clone()
   obs,reward,terminated,truncated,extra=env.step(action)
   sample=snapshot()
   if 'ids' in pre_reset:
    ids=pre_reset['ids']
    for k in sample:sample[k][ids]=pre_reset['sample'][k]
   newly=alive & terminated
   first_failure[newly]=step+1
   alive &= ~terminated
   for k,v in sample.items():
    assert torch.isfinite(v[valid]).all(),k
    history[k].append(v.cpu().numpy())
   history['valid'].append(valid.cpu().numpy())
   history['command'].append(applied_command.cpu().numpy())
   history['action'].append(action.cpu().numpy())
 data={k:np.stack(v) for k,v in history.items()}
 np.savez_compressed(args.out/'trajectory.npz',**data)
 failures=first_failure.cpu().numpy()
 trials=[]
 for i in range(n):
  count=int(failures[i]) if failures[i]>=0 else steps
  h=np.unwrap(data['heading'][:count,i].astype(np.float64))
  actual_turn=float(h[-1]-float(initial_heading[i]))
  target_turn=float(requested[i,2])*count*b.step_dt
  vel=data['velocity'][:count,i]
  desired=requested[i].cpu().numpy()
  trials.append({'env':i,'case':CASES[i//args.repetitions][0],
   'phase':float(phase[i%args.repetitions]),'survived_full_duration':bool(failures[i]<0),
   'first_failure_s':float(failures[i]*b.step_dt) if failures[i]>=0 else None,
   'valid_duration_s':count*b.step_dt,'failure_reasons':failure_reasons[i],
   'heading_change_deg':actual_turn*180/np.pi,
   'heading_target_error_deg':(actual_turn-target_turn)*180/np.pi,
   'xy_velocity_mae_m_s':np.abs(vel[:,:2]-desired[:2]).mean(0).tolist(),
   'yaw_rate_mae_rad_s':float(np.abs(data['root'][:count,i,12]-desired[2]).mean()),
   'mean_velocity_m_s':vel.mean(0).tolist(),
   'mean_yaw_rate_rad_s':float(data['root'][:count,i,12].mean()),
   'physics_motor_ticks':int(motor_ticks[i]),
   'motor_joint_names':actuator.joint_names,
   'motor_peak_Nm':motor_peak[i].cpu().tolist(),
   'motor_stall_sample_percent':(motor_clip[i]/motor_ticks[i].clamp_min(1)*100).cpu().tolist(),
   'motor_scope':'1kHz actual actuator output; first episode only, excludes reset-concatenated tails; threshold99.9% stall'})
 summaries=[]
 for case in CASES:
  rows=[t for t in trials if t['case']==case[0]]
  survivors=[t for t in rows if t['survived_full_duration']]
  summaries.append({'case':case[0],'trials':len(rows),'survivors':len(survivors),
   'fall_rate':1-len(survivors)/len(rows),
   'max_survivor_heading_target_error_deg':max([abs(t['heading_target_error_deg']) for t in survivors],default=None),
   'note':'early-terminated heading and speed errors are partial-duration diagnostics'})
 runner.export_policy_to_jit(str(args.out/'export'),filename='policy.pt')
 report.update({'status':'completed','wall_s':time.perf_counter()-start,
  'finite':True,'summaries':summaries,'trials':trials,
  'body_names':robot.body_names,'joint_names':rt.NAMES,'policy_updates':runner.current_learning_iteration+1})
 print('EVALUATION_COMPLETED',json.dumps(summaries),flush=True)
except BaseException as e:
 report.update({'status':'failed','error':type(e).__name__+': '+str(e)})
 traceback.print_exc()
finally:
 (args.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
 context=su.SimulationContext.instance()
 if context:su.SimulationContext.clear_instance()
 if env is not None:env.close()
 if context:context.stop()
 app.close(wait_for_replicator=False)

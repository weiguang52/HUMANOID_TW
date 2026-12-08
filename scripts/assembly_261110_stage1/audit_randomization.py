"""Targeted startup/interval randomization checks, separate from PPO smoke."""
from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import json,torch
import gymnasium as gym,isaaclab.sim as su
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyEnvCfg
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.runtime import sensors
R=Path(__file__).resolve().parents[2];P=R/'validation_artifacts/assembly_261110_stage1'
cfg=AssemblyEnvCfg();cfg.scene.num_envs=16;cfg.seed=42
env=gym.make('Unitree-TW-Assembly261110-Velocity',cfg=cfg);base=env.unwrapped;env.reset();a=base.scene['robot']
ids,names=a.find_bodies(['base_link','head'],preserve_order=True)
mass=a.root_physx_view.get_masses();ratios=mass[:,ids]/a.data.default_mass[:,ids].cpu()
assert ratios.min()>=.95-1e-6 and ratios.max()<=1.05+1e-6
material=a.root_physx_view.get_material_properties()
assert material[:,:,0].min()>=.7-1e-6 and material[:,:,0].max()<=1.1+1e-6
assert material[:,:,1].min()>=.6-1e-6 and material[:,:,1].max()<=1.+1e-6
assert (material[:,:,1]<=material[:,:,0]+1e-6).all()
bias=sensors(base).bias;assert bias.abs().max()<=.01 and torch.any(bias!=0)
before=a.data.root_lin_vel_w[:,:2].clone()
# The10-update smoke lasts4.8 simulated seconds; explicitly exercise the8-12s push term here.
base.event_manager.apply(mode='interval',dt=12.)
after=a.data.root_lin_vel_w[:,:2].clone();delta=after-before
assert delta.abs().max()<=.04+1e-6 and torch.any(delta!=0)
for _ in range(24):
 obs,reward,terminated,time_out,info=env.step(torch.zeros((16,30),device=base.device))
 assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
result={'passed':True,'num_envs':16,'mass_bodies':names,'mass_scale_minmax':[float(ratios.min()),float(ratios.max())],'friction_static_minmax':[float(material[:,:,0].min()),float(material[:,:,0].max())],'friction_dynamic_minmax':[float(material[:,:,1].min()),float(material[:,:,1].max())],'max_gyro_bias_rad_s':float(bias.abs().max()),'max_push_velocity_delta_m_s':float(delta.abs().max()),'push_rows_affected':int(torch.any(delta!=0,dim=1).sum()),'post_push_control_steps':24,'ppo_updates':0,'scope':'Startup ranges and actual interval push binding; not20s robustness acceptance.'}
(P/'randomization_audit.json').write_text(json.dumps(result,indent=2)+'\n');print('RANDOMIZATION_AUDIT',result,flush=True)
context=su.SimulationContext.instance();su.SimulationContext.clear_instance();env.close();context.stop();app.close(wait_for_replicator=False)

"""Export actual Isaac observation/action traces for a separate NumPy alignment audit."""
from pathlib import Path
import argparse,json
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();AppLauncher.add_app_launcher_args(p);args=p.parse_args()
app=AppLauncher(args).app
import torch,numpy as np,gymnasium as gym
import unitree_rl_lab.tasks
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.env_cfg import AssemblyPlayCfg
from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import runtime as rt
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.yaw_weight_v11 import configure
O=Path('/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/diagnostic_s2s_probe')
O.mkdir(exist_ok=True)
cfg=AssemblyPlayCfg();configure(cfg);cfg.scene.num_envs=1;cfg.sim.device=args.device
env=gym.make('Unitree-TW-Assembly261110-Velocity',cfg=cfg);b=env.unwrapped;env.reset()
r=b.scene['robot'];ids=rt.joint_ids(b);act=b.action_manager.get_term('joint_positions')
a=r.actuators['servo'];order=[a.joint_names.index(n) for n in rt.NAMES]
b._phase_offsets[:]=.125
meta={'joint_names':rt.NAMES,'default':r.data.default_joint_pos[0,ids].tolist(),'limits':r.data.joint_pos_limits[0,ids].tolist(),'root_default':r.data.default_root_state[0].tolist(),'asset_joint_names':r.joint_names,'scale':[rt.SCALES[n] for n in rt.NAMES]}
(O/'isaac_contract.json').write_text(json.dumps(meta,indent=2))
history=[]
for step in range(8):
 action=torch.zeros(1,30,device=b.device) if step<2 else torch.linspace(-2,2,30,device=b.device)[None]*(-1 if step%2 else 1)
 previous=act.previous.clone()
 obs,reward,term,trunc,extra=env.step(action)
 sensed=rt.sensors(b).read()[0]
 ordered=torch.cat((sensed[:6],sensed[6:36][ids],sensed[36:66][ids],sensed[66:70]))
 history.append({'step':step+1,'input':action[0].tolist(),'previous_before':previous[0].tolist(),'processed':act.processed_actions[0].tolist(),'sensor':ordered.tolist(),'command':b.command_manager.get_command('base_velocity')[0].tolist(),'applied':a.applied_position_target[0,order].tolist(),'phase_offset':float(b._phase_offsets[0]),'obs':obs['policy'][0].tolist(),'root':r.data.root_state_w[0].tolist(),'q':r.data.joint_pos[0,ids].tolist(),'qd':r.data.joint_vel[0,ids].tolist()})
(O/'isaac_alignment_trace.json').write_text(json.dumps(history,indent=2))
print('ALIGNMENT_EXPORT_COMPLETE',flush=True)
env.close();app.close()

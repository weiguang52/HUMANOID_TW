from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import sys
import json,numpy as np,torch
from scipy.spatial.transform import Rotation
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation,ArticulationCfg
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
full30='--full30' in sys.argv
a=np.load(P/('random100_pinocchio_full30.npz' if full30 else 'random100_pinocchio.npz'));names=a['joint_names'].tolist();links=a['link_names'].tolist()
sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.001,device='cuda:0'))
cfg=ArticulationCfg(prim_path='/World/Robot',spawn=sim_utils.UsdFileCfg(usd_path=str(ROOT/'assets/assembly_261110/usd/robot.usd'),rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True)),init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,0.),joint_pos={'.*':0.}),actuators={})
robot=Articulation(cfg);sim.reset();ids,resolved=robot.find_joints(names,preserve_order=True);assert resolved==names
body_ids=[robot.body_names.index(n) for n in links];out=[]
for row in a['joint_pos']:
 q=torch.zeros_like(robot.data.default_joint_pos);q[:,ids]=torch.tensor(row,device=sim.device,dtype=torch.float32)
 robot.write_joint_state_to_sim(q,torch.zeros_like(q));sim.forward();robot.update(.001)
 pos=robot.data.body_link_pos_w[0,body_ids].cpu().numpy();quat=robot.data.body_link_quat_w[0,body_ids].cpu().numpy()
 T=np.tile(np.eye(4),(len(links),1,1));T[:,:3,3]=pos;T[:,:3,:3]=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix();out.append(T)
out=np.asarray(out);ref=a['pin_original_30' if full30 else 'pin_original_28'];dp=np.linalg.norm(out[...,:3,3]-ref[...,:3,3],axis=-1);dr=Rotation.from_matrix((np.swapaxes(ref[...,:3,:3],-1,-2)@out[...,:3,:3]).reshape(-1,3,3)).magnitude().reshape(dp.shape)
r={'passed':bool(dp.max()<1e-5 and dr.max()<1e-4),'samples':100,'links':31,'ankle_roll_reference_zero':not full30,'max_position_m':float(dp.max()),'max_rotation_rad':float(dr.max()),'physics_steps':0,'ppo_steps':0,'scope':'Actual Isaac link poses after explicit joint writes and forward, compared to original Pinocchio; compiled engine FK only'}
(P/('isaac_fk_full30_audit.json' if full30 else 'isaac_fk_audit.json')).write_text(json.dumps(r,indent=2)+'\n');np.savez_compressed(P/('isaac_random100_full30_fk.npz' if full30 else 'isaac_random100_fk.npz'),poses=out);print('ISAAC_FK_RESULT',r,flush=True)
assert r['passed'];sim_utils.SimulationContext.clear_instance();sim.stop();app.close(wait_for_replicator=False)

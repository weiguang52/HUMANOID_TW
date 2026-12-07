"""Kinematic-only 50Hz representative clip exports; never steps physics."""
from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import json,numpy as np,torch
from scipy.spatial.transform import Rotation
import isaaclab.sim as su
from isaaclab.assets import Articulation,ArticulationCfg
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
sim=su.SimulationContext(su.SimulationCfg(dt=.001,device='cuda:0'))
cfg=ArticulationCfg(prim_path='/World/Robot',spawn=su.UsdFileCfg(usd_path=str(ROOT/'assets/assembly_261110/usd/robot.usd'),rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=True),articulation_props=su.ArticulationRootPropertiesCfg(fix_root_link=False)),init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,0.),joint_pos={'.*':0.}),actuators={})
robot=Articulation(cfg);sim.reset()
corners={x['side']+'_foot_terminal':np.array(x['expected_body_local_corners']) for x in json.loads((P/'sole_local_corner_audit.json').read_text())['feet']}
reports=[]
for source in json.loads((P/'representative_source_manifest.json').read_text())['sources']:
 clip=source['id'];a=np.load(P/'motions50'/(clip+'_pin.npz'));names=a['joint_names'].tolist();links=a['link_names'].tolist()
 ids,resolved=robot.find_joints(names,preserve_order=True);assert resolved==names
 body_ids=[robot.body_names.index(n) for n in links]
 first=a['pin_original_28'][0]
 sole0=np.concatenate([(np.c_[c,np.ones(8)]@first[links.index(n)].T)[:,:3] for n,c in corners.items()])
 root_z=-float(sole0[:,2].min())+1e-6
 root=torch.zeros_like(robot.data.default_root_state);root[:,2]=root_z;root[:,3]=1.
 robot.write_root_state_to_sim(root)
 out=[]
 for row in a['joint_pos']:
  q=torch.zeros_like(robot.data.default_joint_pos);q[:,ids]=torch.tensor(row,device=sim.device,dtype=torch.float32)
  robot.write_joint_state_to_sim(q,torch.zeros_like(q));sim.forward();robot.update(.001)
  pos=robot.data.body_link_pos_w[0,body_ids].cpu().numpy()
  quat=robot.data.body_link_quat_w[0,body_ids].cpu().numpy()
  T=np.tile(np.eye(4),(len(links),1,1));T[:,:3,3]=pos;T[:,:3,:3]=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix();out.append(T)
 out=np.array(out);base_out=out.copy();base_out[...,:3,3]-=np.array([0.,0.,root_z])
 checks=[]
 for label in ['pin_original_28','pin_original_30','pin_derived_30']:
  ref=a[label];dp=np.linalg.norm(base_out[...,:3,3]-ref[...,:3,3],axis=-1)
  dr=Rotation.from_matrix((np.swapaxes(ref[...,:3,:3],-1,-2)@base_out[...,:3,:3]).reshape(-1,3,3)).magnitude()
  checks.append({'pair':'isaac_vs_'+label,'max_position_m':float(dp.max()),'max_rotation_rad':float(dr.max()),'passed':bool(dp.max()<1e-5 and dr.max()<1e-4)})
 heights=[]
 for n,c in corners.items():
  T=out[:,links.index(n)]
  pts=np.einsum('tij,cj->tci',T[:,:3,:3],c)+T[:,:3,3,None].transpose(0,2,1)
  heights.append(pts[:,:,2].min(axis=1))
 heights=np.array(heights).T
 body_pos=out[...,:3,3].copy()
 quat_xyzw=Rotation.from_matrix(out[...,:3,:3].reshape(-1,3,3)).as_quat().reshape(len(out),len(links),4)
 body_quat=quat_xyzw[:,:,[3,0,1,2]]
 for t in range(1,len(out)):
  flip=np.sum(body_quat[t-1]*body_quat[t],axis=1)<0;body_quat[t,flip]*=-1
 body_lin_vel=np.gradient(body_pos,.02,axis=0)
 body_ang_vel=np.empty_like(body_pos)
 for i in range(len(out)):
  l=max(i-1,0);r=min(i+1,len(out)-1)
  delta=out[r,:,:3,:3]@np.swapaxes(out[l,:,:3,:3],-1,-2)
  body_ang_vel[i]=Rotation.from_matrix(delta).as_rotvec()/((r-l)*.02)
 roots=np.zeros((len(out),13));roots[:,2]=root_z;roots[:,3]=1.
 np.savez_compressed(P/'motions50'/(clip+'_isaac50.npz'),fps=50.,time=a['time'],joint_names=np.array(names),body_names=np.array(links),joint_pos=a['joint_pos'],joint_vel=a['joint_vel'],root_state_w=roots,body_pos_w=body_pos,body_quat_w=body_quat,body_lin_vel_w=body_lin_vel,body_ang_vel_w=body_ang_vel,sole_min_heights=heights)
 report={'clip':clip,'frames':len(out),'fps':50,'clipped_fraction':0.,'root_mode':'fixed native solver base, single constant initial sole grounding translation; no human world-root reconstruction','root_height_m':root_z,'initial_min_sole_height_m':float(heights[0].min()),'all_frame_min_sole_height_m':float(heights.min()),'checks':checks,'physics_steps':0,'ppo_steps':0,'passed':all(x['passed'] for x in checks) and bool(heights[0].min()>=-1e-7)}
 (P/'motions50'/(clip+'_isaac_audit.json')).write_text(json.dumps(report,indent=2)+'\n')
 print('MOTION_ISAAC_FK',report,flush=True);reports.append(report)
(P/'representative_motion_isaac_audit.json').write_text(json.dumps({'clips':reports,'passed':all(x['passed'] for x in reports),'physics_steps':0,'ppo_steps':0},indent=2)+'\n')
su.SimulationContext.clear_instance();sim.stop();app.close(wait_for_replicator=False)
assert all(x['passed'] for x in reports)

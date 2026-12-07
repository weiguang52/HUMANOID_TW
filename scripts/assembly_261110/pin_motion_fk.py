"""Prepare 50Hz, zero-offset references and true three-source Pinocchio FK."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pinocchio as pin
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
sys.path.insert(0,str(ROOT/'scripts/practice9'))
from leg_yaw_interpolation import interpolate
from motion_contract import map_native
contract=json.loads((ROOT/'assets/assembly_261110/contract.json').read_text())
names=contract['joint_names'];links=[x['link'] for x in json.loads((P/'asset_audit.json').read_text())['links']]
UP=ROOT.parent/'tw_retargeting_stage0_14a9a993/IKRetargeting_V3'
models=[('pin_original_28',UP/'assets/Assembly_261110_ik/urdf/Assembly_261110_ik.urdf'),('pin_original_30',ROOT.parent/'Traditional_Balance_Control/assets/robot/Assembly_261110_ankle_roll.urdf'),('pin_derived_30',ROOT/'assets/assembly_261110/assembly_261110_30dof_s74x33.urdf')]
for source in json.loads((P/'representative_source_manifest.json').read_text())['sources']:
 name=source['id'];path=P/'retarget_native90'/name/(name+'.npy')
 raw=np.load(path,allow_pickle=False)
 assert raw.ndim==2 and raw.shape[1]==28 and len(raw)>2 and np.isfinite(raw).all()
 # This is the pinned emitted stream timeline, including its causal startup.
 # No speedup, source retiming, joint clipping, or old coordinate offsets.
 ts=np.arange(len(raw))/90.;tt=np.arange(int(np.floor(ts[-1]*50+1e-8))+1)/50.
 q28=interpolate(raw,ts,tt,[(2,4),(8,10)])
 q=map_native(q28,names[:28])
 out={'joint_pos':q,'joint_names':np.array(names),'link_names':np.array(links),'time':tt,'fps':50.,'joint_vel':np.gradient(q,.02,axis=0)}
 for label,path_model in models:
  model=pin.buildModelFromUrdf(str(path_model));data=model.createData();poses=[]
  for row in q:
   x=np.zeros(model.nq)
   for n,v in zip(names,row):
    if model.existJointName(n):x[model.joints[model.getJointId(n)].idx_q]=v
   pin.forwardKinematics(model,data,x);pin.updateFramePlacements(model,data)
   poses.append([data.oMf[model.getFrameId(n)].homogeneous.copy() for n in links])
  out[label]=np.array(poses)
 target=P/'motions50';target.mkdir(exist_ok=True)
 np.savez_compressed(target/(name+'_pin.npz'),**out)
 report={'source':source,'native_file':str(path),'native_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'native_frames':len(raw),'output_frames':len(q),'fps':50,'clipped_fraction':0.,'ankle_roll_zero':bool(np.all(q[:,28:]==0)),'joint_mapping':'same names, same signs, zero offsets','timeline':'90Hz emitted stream resampled to50Hz, no time scaling','root_mode':'fixed native solver base; grounding is a single initial translation, not human world-root recovery','physics_steps':0,'ppo_steps':0}
 (target/(name+'_contract.json')).write_text(json.dumps(report,indent=2)+'\n')
 print('MOTION_PIN_PREPARED',name,len(q),flush=True)

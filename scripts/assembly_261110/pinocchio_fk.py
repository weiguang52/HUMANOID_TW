"""Export true Pinocchio FK for pinned original IK and the 30-DoF source geometry."""
from pathlib import Path
import sys
import json,numpy as np,pinocchio as pin
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
def main():
 c=json.loads((ROOT/'assets/assembly_261110/contract.json').read_text());names=c['joint_names'];limits=np.array([c['limits'][n] for n in names]);rng=np.random.default_rng(22)
 full30='--full30' in sys.argv
 q=rng.uniform(limits[:,0],limits[:,1],(100,30))
 if not full30:q[:,28:]=0
 links=[x['link'] for x in json.loads((P/'asset_audit.json').read_text())['links']]
 source=ROOT.parent/'tw_retargeting_stage0_14a9a993/IKRetargeting_V3/assets/Assembly_261110_ik/urdf/Assembly_261110_ik.urdf'
 full=ROOT.parent/'Traditional_Balance_Control/assets/robot/Assembly_261110_ankle_roll.urdf'
 out={'joint_pos':q,'joint_names':np.asarray(names),'link_names':np.asarray(links)}
 for label,path in [('pin_original_28',source),('pin_original_30',full),('pin_derived_30',ROOT/'assets/assembly_261110/assembly_261110_30dof_s74x33.urdf')]:
  if full30 and label=='pin_original_28':continue
  model=pin.buildModelFromUrdf(str(path));data=model.createData();result=[]
  for row in q:
   x=np.zeros(model.nq)
   for name,v in zip(names,row):
    if model.existJointName(name):x[model.joints[model.getJointId(name)].idx_q]=v
   pin.forwardKinematics(model,data,x);pin.updateFramePlacements(model,data)
   result.append([data.oMf[model.getFrameId(n)].homogeneous.copy() for n in links])
  out[label]=np.array(result)
 np.savez_compressed(P/('random100_pinocchio_full30.npz' if full30 else 'random100_pinocchio.npz'),**out)
 print('PINOCCHIO_RANDOM100_OK',pin.__version__,len(links),flush=True)
if __name__=='__main__':main()

"""Compare actual independent Pinocchio with actual original TBC MuJoCo FK; no steps."""
from pathlib import Path
import sys
import json,numpy as np,mujoco
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
def main():
 full30='--full30' in sys.argv
 a=np.load(P/('random100_pinocchio_full30.npz' if full30 else 'random100_pinocchio.npz'));names=a['joint_names'].tolist();links=a['link_names'].tolist()
 path=ROOT.parent/'Traditional_Balance_Control/results/reference/silicone_sole_74x33_20261205/models/S74x33/robot.xml'
 m=mujoco.MjModel.from_xml_path(str(path));d=mujoco.MjData(m);out=[]
 for row in a['joint_pos']:
  mujoco.mj_resetData(m,d)
  for n,v in zip(names,row):d.qpos[m.jnt_qposadr[m.joint(n).id]]=v
  mujoco.mj_forward(m,d)
  b=m.body('base_link').id;Rb=d.xmat[b].reshape(3,3);pb=d.xpos[b];poses=[]
  for n in links:
   b=m.body(n).id;T=np.eye(4);T[:3,:3]=Rb.T@d.xmat[b].reshape(3,3);T[:3,3]=Rb.T@(d.xpos[b]-pb);poses.append(T)
  out.append(poses)
 out=np.asarray(out);rows=[]
 for label in ['pin_original_28','pin_original_30','pin_derived_30']:
  if label not in a:continue
  ref=a[label];dp=np.linalg.norm(ref[...,:3,3]-out[...,:3,3],axis=-1);dR=np.swapaxes(ref[...,:3,:3],-1,-2)@out[...,:3,:3];dr=Rotation.from_matrix(dR.reshape(-1,3,3)).magnitude().reshape(dp.shape)
  rows.append(dict(pair=label+'_vs_tbc_mujoco',max_position_m=float(dp.max()),max_orientation_rad=float(dr.max()),passed=bool(dp.max()<1e-5 and dr.max()<1e-4)))
 report=dict(physics_steps=0,ppo_steps=0,seed=22,samples=100,joints=30,ankle_roll_zero_for_original_28dof_compatibility=not full30,links=31,checks=rows,
  isaac_validated=False,scope='CPU pairwise FK only; pending Isaac USD and representative-motion checks',passed_cpu=all(x['passed'] for x in rows))
 (P/('cpu_fk_full30_audit.json' if full30 else 'cpu_fk_audit.json')).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
 assert report['passed_cpu']
if __name__=='__main__':main()

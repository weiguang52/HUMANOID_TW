from pathlib import Path
import sys,json,hashlib,numpy as np,mujoco
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0';T=ROOT.parent/'Traditional_Balance_Control';sys.path.insert(0,str(T))
from tbc.controller import WalkingController
from tbc.config import ControlParams,ActuationParams
source=T/'results/reference/silicone_sole_74x33_20261205/models/S74x33/robot.xml';m=mujoco.MjModel.from_xml_path(str(source));ctrl=WalkingController(m,ControlParams(),ActuationParams());q,p,R=ctrl.standing_pose();k=ctrl.kin_ik
contract=json.loads((ROOT/'assets/assembly_261110/contract.json').read_text());names=contract['joint_names'];angles=[float(k.d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in names]
assert all(contract['limits'][n][0]-1e-6<=v<=contract['limits'][n][1]+1e-6 for n,v in zip(names,angles))
state={'joint_names':names,'joint_pos':angles,'root_pos':k.d.qpos[:3].tolist(),'root_quat_wxyz':k.d.qpos[3:7].tolist(),'initial_clearance_m':.0005,'source_model_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'scope':'Common nominal geometric IK initial state; derived mass must be used independently in both dynamic runs','ppo_steps':0}
state['root_pos'][2]+=.0005;(P/'standing_initial_state.json').write_text(json.dumps(state,indent=2)+'\n');print('STANDING_INITIAL_STATE',len(angles),state['root_pos'])

"""Stage0 physical mirror in the actual default-relative policy coordinates."""
from pathlib import Path
import json,torch
ROOT=Path(__file__).resolve().parents[7]
NOM=json.loads((Path(__file__).parent/'robot_contract.json').read_text())['nominal']
CONTRACT=json.loads((ROOT/'validation_artifacts/assembly_261110_stage0/mirror_contract.json').read_text())
NAMES=NOM['joint_names']
BYNAME={x['name']:x for x in CONTRACT['joints']}
PERM=[NAMES.index(BYNAME[n]['partner']) for n in NAMES]
SIGN=[BYNAME[n]['sign'] for n in NAMES]
def _scale(n):
 if n in ('Lfoot_joint','Rfoot_joint'):return .10
 if 'knee_pitch' in n:return .25
 if 'hip_pitch' in n:return .20
 if 'ankle_pitch' in n:return .15
 if n.startswith(('neck','waist')):return .05
 if n.startswith(('left_hip','right_hip','left_ankle','right_ankle')):return .10
 return .08
SCALE=[_scale(n) for n in NAMES]
def tensors(x):
 sign=x.new_tensor(SIGN);nom=x.new_tensor(NOM['joint_pos']);scale=x.new_tensor(SCALE)
 offset=sign*nom[PERM]-nom
 return sign,offset,scale
def mirror_joints(x,relative=False,action=False):
 sign,offset,scale=tensors(x);out=x[...,PERM]*sign
 if relative:out=out+offset
 if action:out=out+offset/scale
 return out
def mirror_observation(x):
 assert x.shape[-1] in (101,104),x.shape
 out=x.clone();o=3 if x.shape[-1]==104 else 0
 if o:out[...,:3]=x[...,:3]*x.new_tensor([1,-1,1])
 out[...,o:o+3]=x[...,o:o+3]*x.new_tensor([-1,1,-1])
 out[...,o+3:o+6]=x[...,o+3:o+6]*x.new_tensor([1,-1,1])
 out[...,o+6:o+9]=x[...,o+6:o+9]*x.new_tensor([1,-1,-1])
 out[...,o+9:o+39]=mirror_joints(x[...,o+9:o+39],relative=True)
 out[...,o+39:o+69]=mirror_joints(x[...,o+39:o+69])
 out[...,o+69:o+99]=mirror_joints(x[...,o+69:o+99],action=True)
 out[...,o+99:o+101]=-x[...,o+99:o+101]
 return out
def data_augmentation(env,obs=None,actions=None):
 aug_obs=None;aug_actions=None
 if obs is not None:
  mirrored=obs.clone()
  for key in obs.keys():
   if key not in ('policy','critic'):raise ValueError('Unknown observation group '+str(key))
   mirrored[key]=mirror_observation(obs[key])
  aug_obs=torch.cat((obs,mirrored),dim=0)
 if actions is not None:aug_actions=torch.cat((actions,mirror_joints(actions,action=True)),dim=0)
 return aug_obs,aug_actions

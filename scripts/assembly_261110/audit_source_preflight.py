"""Read-only Stage 0 prerequisite audit; never modify robot assets or simulate."""
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
TBC=ROOT.parent/'Traditional_Balance_Control'
UP=ROOT.parent/'tw_retargeting_stage0_14a9a993'
OUT=ROOT/'validation_artifacts/assembly_261110_stage0'
S=np.diag([-1.,1.,1.]) # Native URDF: +y forward, -x left.
def fmt(x):return np.asarray(x).tolist()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def xyz(e,key='xyz'):
 return np.fromstring(e.get(key,'0 0 0') if e is not None else '0 0 0',sep=' ')
def transform(e):
 t=np.eye(4);t[:3,3]=xyz(e);t[:3,:3]=Rotation.from_euler('xyz',xyz(e,'rpy')).as_matrix();return t
def load(path):
 root=ET.parse(path).getroot();links={x.get('name'):x for x in root.findall('link')}
 joints={x.get('name'):x for x in root.findall('joint')}
 roots=set(links)-{x.find('child').get('link') for x in joints.values()};assert len(roots)==1
 poses={roots.pop():np.eye(4)};pending=dict(joints)
 while pending:
  for name,j in list(pending.items()):
   p=j.find('parent').get('link');c=j.find('child').get('link')
   if p in poses:poses[c]=poses[p]@transform(j.find('origin'));del pending[name]
 return links,joints,poses
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 src=TBC/'assets/robot/Assembly_261110_ankle_roll.urdf'
 ik=UP/'IKRetargeting_V3/assets/Assembly_261110_ik/urdf/Assembly_261110_ik.urdf'
 links,joints,poses=load(src);il,ij,ip=load(ik);assert set(links)==set(il) and len(links)==31
 fk=[]
 for n in links:
  a=poses[n];b=ip[n]
  fk.append(dict(link=n,position_error_m=float(np.linalg.norm(a[:3,3]-b[:3,3])),orientation_error_rad=float(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude())))
 pairs=[]
 for n,node in links.items():
  if not n.startswith('left_'):continue
  other='right_'+n[5:];assert other in links
  def inert(n):
   e=links[n].find('inertial');p=poses[n]@transform(e.find('origin'));a=e.find('inertia').attrib
   I=np.array([[float(a['ixx']),float(a['ixy']),float(a['ixz'])],[float(a['ixy']),float(a['iyy']),float(a['iyz'])],[float(a['ixz']),float(a['iyz']),float(a['izz'])]])
   return float(e.find('mass').get('value')),p[:3,3],p[:3,:3]@I@p[:3,:3].T
  lm,lc,li=inert(n);rm,rc,ri=inert(other)
  delta=poses[other][:3,3]-S@poses[n][:3,3]
  pairs.append(dict(left=n,right=other,left_mass_kg=lm,right_mass_kg=rm,mass_difference_kg=rm-lm,
   zero_frame_reflection_error_m=float(np.linalg.norm(delta)),zero_frame_delta_m=fmt(delta),
   world_com_reflection_error_m=float(np.linalg.norm(rc-S@lc)),world_inertia_reflection_max_abs=float(np.max(abs(ri-S@li@S))),
   best_possible_max_original_frame_error_under_exact_symmetry_m=float(np.linalg.norm(delta)/2)))
 report=dict(stage='0',ppo_training_steps=0,physics_steps=0,asset_writes=0,
  source_urdf=str(src),source_sha256=sha(src),upstream_ik_urdf=str(ik),upstream_ik_sha256=sha(ik),
  upstream_commit='14a9a99391fd279703379105a0b4661afea527f1',
  reflection_plane='native URDF x=0; +y forward, -x left; corresponds to standard sagittal plane',
  original_three_repo_claim_scope='TBC vs upstream URDF zero-pose link frames only; not a completed three-engine or random-angle audit',
  source_zero_fk=fk,link_pairs=pairs,
  maximum_source_fk_position_m=max(x['position_error_m'] for x in fk),
  maximum_source_fk_orientation_rad=max(x['orientation_error_rad'] for x in fk),
  geometric_conflict_with_unmodified_source_fk=any(x['zero_frame_reflection_error_m']>2e-5+1e-6 for x in pairs),
  proof='For exact reflected pair B=S*A, triangle inequality implies original-pair discrepancy <= error_left + error_right. A discrepancy >2e-5m precludes keeping both source-frame errors <1e-5m, even with optimally split edits. A 1e-6m allowed mirror tolerance changes the bound to2.1e-5m.',
  status='prerequisite_review_required')
 (OUT/'source_preflight.json').write_text(json.dumps(report,indent=2)+'\n')
 for x in pairs:print(x['left'], 'frame_mirror_mm=',round(x['zero_frame_reflection_error_m']*1000,6),'mass_delta_g=',round(x['mass_difference_kg']*1000,6))
 print('SOURCE_FK',report['maximum_source_fk_position_m'],report['maximum_source_fk_orientation_rad'])
 print('CONFLICT',report['geometric_conflict_with_unmodified_source_fk'])
if __name__=='__main__':main()

"""Build opt-in inertially symmetric Assembly asset; preserve all joint kinematics."""
from pathlib import Path
import copy,json,re,shutil,hashlib,xml.etree.ElementTree as ET
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
from audit_source_preflight import load,S,sha
ROOT=Path(__file__).resolve().parents[2]
TBC=ROOT.parent/'Traditional_Balance_Control'
UP=ROOT.parent/'tw_retargeting_stage0_14a9a993'
OUT=ROOT/'validation_artifacts/assembly_261110_stage0'
ASSET=ROOT/'assets/assembly_261110'
fmt=lambda x:' '.join(format(float(v),'.17g') for v in np.asarray(x).reshape(-1))
def source_limits():
 cpp=UP/'IKRetargeting_V3/src/robot.cpp';text=cpp.read_text()
 names=re.findall(r'"([^"]+)"',re.search(r'static const std::vector<std::string> names\s*=\s*\{(.*?)\};',text,re.S).group(1))
 table=re.search(r'static constexpr float limits\[28\]\[2\]\s*=\s*\{(.*?)\};',text,re.S).group(1)
 neck=re.search(r'neck_limit_rad\s*=\s*([0-9.]+)f',text).group(1)
 pairs=re.findall(r'\{([^{}]+)\}',table);assert len(names)==len(pairs)==28
 limits={}
 for n,pair in zip(names,pairs):
  values=[float(np.float32(float(x.strip().replace('neck_limit_rad',neck).rstrip('f')))) for x in pair.split(',')]
  limits[n]=values
 return names,limits,cpp
def inert(node,W):
 e=node.find('inertial');origin=e.find('origin')
 xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ')
 a=e.find('inertia').attrib;I=np.array([[float(a['ixx']),float(a['ixy']),float(a['ixz'])],[float(a['ixy']),float(a['iyy']),float(a['iyz'])],[float(a['ixz']),float(a['iyz']),float(a['izz'])]])
 R=W[:3,:3]@Rotation.from_euler('xyz',rpy).as_matrix()
 return float(e.find('mass').get('value')),W[:3,3]+W[:3,:3]@xyz,R@I@R.T
def set_inert(node,W,m,c,I):
 e=node.find('inertial');e.find('mass').set('value',fmt([m]));e.find('origin').set('xyz',fmt(W[:3,:3].T@(c-W[:3,3])));e.find('origin').set('rpy','0 0 0')
 I=W[:3,:3].T@I@W[:3,:3];assert np.linalg.eigvalsh(I).min()>0
 a=e.find('inertia')
 for key,i,j in [('ixx',0,0),('iyy',1,1),('izz',2,2),('ixy',0,1),('ixz',0,2),('iyz',1,2)]:a.set(key,fmt([I[i,j]]))
def main():
 ASSET.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 src=TBC/'assets/robot/Assembly_261110_ankle_roll.urdf'
 links,joints,poses=load(src);root=ET.parse(src).getroot();dest={e.get('name'):e for e in root.findall('link')}
 names,limits,cpp=source_limits();limits.update(Lfoot_joint=[-.79,.79],Rfoot_joint=[-.79,.79])
 before={n:inert(e,poses[n]) for n,e in links.items()}
 for n,e in dest.items():
  if n.startswith('right_'):
   m,c,I=before['left_'+n[6:]];set_inert(e,poses[n],m,S@c,S@I@S)
  elif not n.startswith('left_'):
   m,c,I=before[n];set_inert(e,poses[n],m,(c+S@c)/2,(I+S@I@S)/2)
 # Joint origins, axes and link frames are intentionally untouched.
 for j in root.findall('joint'):
  n=j.get('name');lo,hi=limits[n];limit=j.find('limit');limit.set('lower',fmt([lo]));limit.set('upper',fmt([hi]))
  limit.set('effort','.3' if n.startswith(('waist','neck','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist')) else '.6');limit.set('velocity','6.5')
 sole_path=TBC/'results/reference/silicone_sole_74x33_20261205/models/S74x33/robot.xml'
 m=mujoco.MjModel.from_xml_path(str(sole_path));sole=[]
 for side in ['left','right']:
  name=side+'_foot_terminal';g=m.geom(side+'_sole_box');assert m.body(int(g.bodyid[0])).name==name
  e=dest[name]
  for collision in list(e.findall('collision')):e.remove(collision)
  collision=ET.SubElement(e,'collision',name=side+'_sole_box')
  q=np.asarray(g.quat);rpy=Rotation.from_quat(q[[1,2,3,0]]).as_euler('xyz')
  ET.SubElement(collision,'origin',xyz=fmt(g.pos),rpy=fmt(rpy));geometry=ET.SubElement(collision,'geometry');ET.SubElement(geometry,'box',size=fmt(2*np.asarray(g.size)))
  sole.append(dict(link=name,origin_xyz=np.asarray(g.pos).tolist(),origin_rpy=rpy.tolist(),dimensions_m=(2*np.asarray(g.size)).tolist()))
 mesh_records=[]
 for mesh in root.findall('.//mesh'):
  old=src.parent/mesh.get('filename');new=ASSET/'meshes'/(re.sub(r'[^A-Za-z0-9_]', '_', old.stem)+old.suffix);new.parent.mkdir(exist_ok=True)
  if not new.exists():shutil.copyfile(old,new)
  assert sha(old)==sha(new);mesh.set('filename','meshes/'+new.name)
  if not any(x['name']==new.name for x in mesh_records):mesh_records.append(dict(name=new.name,sha256=sha(new),bytes=new.stat().st_size))
 target=ASSET/'assembly_261110_30dof_s74x33.urdf';ET.indent(root);ET.ElementTree(root).write(target,encoding='utf-8',xml_declaration=True)
 dl,dj,dp=load(target)
 for n,j in joints.items():
  for tag in ['origin','axis','parent','child']:assert ET.tostring(j.find(tag))==ET.tostring(dj[n].find(tag)),(n,tag)
 rows=[];maxerr=0.
 for n,e in dl.items():
  bm,bc,bI=before[n];am,ac,aI=inert(e,dp[n])
  if n.startswith('right_'):
   lm,lc,lI=inert(dl['left_'+n[6:]],dp['left_'+n[6:]])
   error=max(abs(am-lm),np.max(abs(ac-S@lc)),np.max(abs(aI-S@lI@S)))
  elif not n.startswith('left_'):error=max(np.max(abs(ac-S@ac)),np.max(abs(aI-S@aI@S)))
  else:error=0.
  maxerr=max(maxerr,error)
  rows.append(dict(link=n,before_mass_kg=bm,after_mass_kg=am,before_com_world_m=bc.tolist(),after_com_world_m=ac.tolist(),before_inertia_world_kgm2=bI.tolist(),after_inertia_world_kgm2=aI.tolist(),mirror_max_abs=float(error)))
 assert maxerr<1e-12
 report=dict(passed=True,ppo_steps=0,physics_steps=0,source_urdf_sha256=sha(src),urdf=str(target),urdf_sha256=sha(target),
  upstream_cpp_sha256=sha(cpp),source_mass_kg=sum(x[0] for x in before.values()),mass_kg=sum(x['after_mass_kg'] for x in rows),
  inertial_mirror_max_abs=maxerr,mirror_scope='zero-pose inertial world tensors; original kinematics and geometry intentionally preserved per user clarification',
  original_joint_geometry_unchanged=True,sole=sole,sole_source_sha256=sha(sole_path),mesh_files=mesh_records,links=rows,
  limits=[dict(name=n,lower=limits[n][0],upper=limits[n][1],source='C++ float32 promoted to double' if n in names else 'TBC ankle roll explicit') for n in names+['Lfoot_joint','Rfoot_joint']])
 (OUT/'asset_audit.json').write_text(json.dumps(report,indent=2)+'\n')
 (ASSET/'contract.json').write_text(json.dumps(dict(contract='assembly_261110_30dof_v4',upstream_commit='14a9a99391fd279703379105a0b4661afea527f1',joint_names=names+['Lfoot_joint','Rfoot_joint'],mapping={n:dict(source=n,sign=1,offset=0) for n in names},constant_joints={'Lfoot_joint':0.,'Rfoot_joint':0.},limits=limits,physics_dt=.001,command_delay=.010,sense_delay=.005),indent=2)+'\n')
 print('ASSET_OK',report['mass_kg'],maxerr,target)
if __name__=='__main__':main()

from pathlib import Path
import sys,json,copy,hashlib,xml.etree.ElementTree as ET
import numpy as np
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW')
sys.path.insert(0,str(ROOT/'scripts/assembly_261110'))
from build_asset import inert,set_inert,fmt
from audit_source_preflight import load,S
SRC=ROOT/'assets/assembly_261110/assembly_261110_30dof_s74x33.urdf'
OUT=ROOT/'assets/assembly_261110_mass_v2'
P=ROOT/'validation_artifacts/assembly_261110_mass_v2';OUT.mkdir(exist_ok=True);P.mkdir(exist_ok=True)
tree=ET.parse(SRC);r=tree.getroot();links={e.get('name'):e for e in r.findall('link')}
head=links['head'];hm,hc,hI=inert(head,np.eye(4))
assert abs(hm-.40908)<1e-5,hm
set_inert(head,np.eye(4),.300,hc,hI*(.300/hm))
base=links['base_link'];bm,bc,bI=inert(base,np.eye(4))
battery_mass=.300;battery_c=np.array([0.,0.,-.025]);size=np.array([.068,.056,.038])
battery_I=battery_mass/12*np.diag([size[1]**2+size[2]**2,size[0]**2+size[2]**2,size[0]**2+size[1]**2])
mass=bm+battery_mass;center=(bm*bc+battery_mass*battery_c)/mass
def shift(m,d):return m*(np.dot(d,d)*np.eye(3)-np.outer(d,d))
merged=bI+shift(bm,bc-center)+battery_I+shift(battery_mass,battery_c-center)
set_inert(base,np.eye(4),mass,center,merged)
for mesh in r.findall('.//mesh'):mesh.set('filename','../assembly_261110/'+mesh.get('filename'))
dst=OUT/'robot.urdf';ET.indent(r);tree.write(dst,encoding='utf-8',xml_declaration=True)
oldlinks,oldj,oldp=load(SRC);newlinks,newj,newp=load(dst)
for n in oldj:assert ET.tostring(oldj[n])==ET.tostring(newj[n])
rows=[];total=0.;weighted=np.zeros(3);maxerr=0.
for n,e in newlinks.items():
 m,c,I=inert(e,newp[n]);total+=m;weighted+=m*c
 if n.startswith('right_'):
  lm,lc,lI=inert(newlinks['left_'+n[6:]],newp['left_'+n[6:]])
  err=max(abs(m-lm),np.abs(c-S@lc).max(),np.abs(I-S@lI@S).max())
 elif not n.startswith('left_'):err=max(np.abs(c-S@c).max(),np.abs(I-S@I@S).max())
 else:err=0.
 maxerr=max(maxerr,float(err));rows.append({'link':n,'mass_kg':m,'mirror_error':float(err)})
assert maxerr<1e-6
report={'ppo_steps':0,'mass_kg':total,'zero_pose_com_base_m':(weighted/total).tolist(),'head_mass_fraction':.300/total,'head_old_mass_kg':hm,'head_inertia_scale':.300/hm,'battery':{'mass_kg':battery_mass,'size_m':size.tolist(),'center_base_m':battery_c.tolist(),'inertia_at_center_kgm2':battery_I.tolist()},'merged_base':{'mass_kg':mass,'com_m':center.tolist(),'inertia_kgm2':merged.tolist()},'links':rows,'max_inertial_mirror_residual':maxerr,'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'urdf_sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'geometry_scope':'Original visuals/collisions/joints preserved; battery represented by merged uniform-box mass/inertia, no extra collision or body.','usd_fk_and_load_validation':'pending'}
(P/'asset_build.json').write_text(json.dumps(report,indent=2)+'\n')
print('MASS_V2_BUILT',total,(weighted/total).tolist(),maxerr)

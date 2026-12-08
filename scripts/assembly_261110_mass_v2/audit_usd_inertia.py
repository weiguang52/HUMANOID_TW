from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import json,sys,xml.etree.ElementTree as ET,numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdPhysics
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_mass_v2'
sys.path.insert(0,str(ROOT/'scripts/assembly_261110'))
from audit_source_preflight import load,S
_,_,poses=load(ROOT/'assets/assembly_261110_mass_v2/robot.urdf')
actual_inertials={}
s=Usd.Stage.Open(str(ROOT/'assets/assembly_261110_mass_v2/usd/robot.usd'));r=ET.parse(ROOT/'assets/assembly_261110_mass_v2/robot.urdf').getroot();links={x.get('name'):x for x in r.findall('link')};rows=[];feet=[]
for p in s.Traverse():
 if p.HasAPI(UsdPhysics.RigidBodyAPI):
  e=links[p.GetName()].find('inertial');a=e.find('inertia').attrib;I=np.array([[float(a['ixx']),float(a['ixy']),float(a['ixz'])],[float(a['ixy']),float(a['iyy']),float(a['iyz'])],[float(a['ixz']),float(a['iyz']),float(a['izz'])]])
  R=Rotation.from_euler('xyz',np.fromstring(e.find('origin').get('rpy','0 0 0'),sep=' ')).as_matrix();I=R@I@R.T
  m=UsdPhysics.MassAPI(p);q=m.GetPrincipalAxesAttr().Get();Q=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix();actual=Q@np.diag(np.asarray(m.GetDiagonalInertiaAttr().Get()))@Q.T
  com=np.fromstring(e.find('origin').get('xyz','0 0 0'),sep=' ');err=float(np.max(abs(actual-I)));ce=float(np.max(abs(np.asarray(m.GetCenterOfMassAttr().Get())-com)))
  T=poses[p.GetName()];actual_inertials[p.GetName()]=(float(m.GetMassAttr().Get()),T[:3,:3]@np.asarray(m.GetCenterOfMassAttr().Get())+T[:3,3],T[:3,:3]@actual@T[:3,:3].T)
  mass=float(m.GetMassAttr().Get()); expected=float(e.find('mass').get('value'))
  rows.append({'mass_kg':mass,'expected_mass_kg':expected,'mass_error_kg':abs(mass-expected),'link':p.GetName(),'inertia_max_abs_kgm2':err,'com_max_abs_m':ce,'passed':err<1e-9 and ce<1e-6 and abs(mass-expected)<1e-6})
 if p.HasAPI(UsdPhysics.CollisionAPI) and any(n in str(p.GetPath()) for n in ['left_foot_terminal','right_foot_terminal']):feet.append({'path':str(p.GetPath()),'type':p.GetTypeName()})
mirror=[]
for name,(mass,c,I) in actual_inertials.items():
 if name.startswith('right_'):
  lm,lc,lI=actual_inertials['left_'+name[6:]]
  error=max(abs(mass-lm),np.abs(c-S@lc).max(),np.abs(I-S@lI@S).max())
 elif not name.startswith('left_'):error=max(np.abs(c-S@c).max(),np.abs(I-S@I@S).max())
 else:continue
 mirror.append({'link':name,'mirror_residual':float(error)})
maxmirror=max(x['mirror_residual'] for x in mirror)
assert maxmirror<1e-6
out={'actual_usd_max_inertial_mirror_residual':maxmirror,'mirror_checks':mirror,'mass_kg':sum(x['mass_kg'] for x in rows),'passed_inertia_com':len(rows)==31 and all(x['passed'] for x in rows),'links':rows,'foot_colliders_inventory':feet,'scope':'Authored inertia/COM only; collision inventory not a geometric pass','ppo_steps':0}
(P/'usd_inertia_audit.json').write_text(json.dumps(out,indent=2)+'\n');print('INERTIA_AUDIT',out['passed_inertia_com'],feet,flush=True);assert out['passed_inertia_com'];app.close()

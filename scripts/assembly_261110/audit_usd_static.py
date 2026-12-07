from pathlib import Path
import json,hashlib
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
from pxr import Usd,UsdPhysics,UsdGeom
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0';asset=ROOT/'assets/assembly_261110/usd/robot.usd'
s=Usd.Stage.Open(str(asset));bodies=[];joints=[];mass=0.
for p in s.Traverse():
 if p.HasAPI(UsdPhysics.RigidBodyAPI):
  m=UsdPhysics.MassAPI(p).GetMassAttr().Get();mass+=float(m or 0);bodies.append({'name':p.GetName(),'path':str(p.GetPath()),'mass':m})
 if p.IsA(UsdPhysics.RevoluteJoint):
  j=UsdPhysics.RevoluteJoint(p);joints.append({'name':p.GetName(),'lower_deg':j.GetLowerLimitAttr().Get(),'upper_deg':j.GetUpperLimitAttr().Get()})
c=json.loads((ROOT/'assets/assembly_261110/contract.json').read_text());a=json.loads((P/'asset_audit.json').read_text());passed=len(bodies)==31 and len(joints)==30 and {x['name'] for x in joints}==set(c['joint_names']) and abs(mass-a['mass_kg'])<1e-6
r={'passed_structure_and_mass':passed,'body_count':len(bodies),'revolute_count':len(joints),'mass_kg':mass,'stage_meters_per_unit':UsdGeom.GetStageMetersPerUnit(s),'bodies':bodies,'joints':joints,'usd_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),'scope':'Authored structure and mass only; FK, collision, full inertia, limits and dynamics still require independent verification','ppo_steps':0}
(P/'usd_static_audit.json').write_text(json.dumps(r,indent=2)+'\n');print('USD_STRUCTURE',passed,len(bodies),len(joints),mass);assert passed

app.close()

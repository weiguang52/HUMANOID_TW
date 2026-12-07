from pathlib import Path
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
from pxr import Usd,UsdPhysics,UsdGeom
import json,numpy as np
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
s=Usd.Stage.Open(str(ROOT/'assets/assembly_261110/usd/robot.usd'));rows=[]
for p in Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()):
 if not p.HasAPI(UsdPhysics.CollisionAPI):continue
 row={'path':str(p.GetPath()),'type':p.GetTypeName(),'instance_proxy':p.IsInstanceProxy()}
 if p.IsA(UsdGeom.Cube):row['size']=UsdGeom.Cube(p).GetSizeAttr().Get()
 if p.IsA(UsdGeom.Mesh):row['points']=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get()).tolist()
 body=p.GetParent()
 while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
 if body:
  row['body_name']=body.GetName();row['body_world_transform']=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(body)).tolist()
 row['world_transform']=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p)).tolist();rows.append(row)
feet=[r for r in rows if any(n in r['path'] for n in ['left_foot_terminal','right_foot_terminal','left_sole_box','right_sole_box'])]
out={'collider_count':len(rows),'foot_colliders':feet,'all_collider_paths':[r['path'] for r in rows],'scope':'Instance proxy traversal inventory; geometric equivalence still requires corner comparison','ppo_steps':0}
(P/'usd_collider_inventory_v2.json').write_text(json.dumps(out,indent=2)+'\n');print('COLLIDER_INVENTORY',len(rows),len(feet),flush=True);app.close()

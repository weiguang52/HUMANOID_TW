"""Initial full-robot collision geometry heights from actual USD plus exported FK."""
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
from pathlib import Path
import json,itertools,numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
R=Path(__file__).resolve().parents[2];P=R/'validation_artifacts/assembly_261110_stage0'
stage=Usd.Stage.Open(str(R/'assets/assembly_261110/usd/robot.usd'))
cache=UsdGeom.XformCache();colliders=[]
for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
 if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
 body=prim
 while body and not body.IsPseudoRoot() and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
 assert body and body.HasAPI(UsdPhysics.RigidBodyAPI)
 shapes=[x for x in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()) if x.IsA(UsdGeom.Mesh) or x.IsA(UsdGeom.Cube)]
 assert shapes,'No supported geometry below collision root '+str(prim.GetPath())
 for shape in shapes:
  if shape.IsA(UsdGeom.Mesh):points=np.array(UsdGeom.Mesh(shape).GetPointsAttr().Get(),dtype=np.float64)
  else:points=np.array(list(itertools.product([-1.,1.],repeat=3)))*float(UsdGeom.Cube(shape).GetSizeAttr().Get())/2
  relative=np.array(cache.GetLocalToWorldTransform(shape))@np.linalg.inv(np.array(cache.GetLocalToWorldTransform(body)))
  local=(np.c_[points,np.ones(len(points))]@relative)[:,:3]
  colliders.append((str(shape.GetPath()),body.GetName(),local))
assert len(colliders)==31
rows=[]
for clip in ['000113','000672','000433','000071']:
 a=np.load(P/'motions50'/(clip+'_isaac50.npz'));names=a['body_names'].tolist();values=[]
 for path,body,local in colliders:
  i=names.index(body);q=a['body_quat_w'][0,i];rot=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
  world=local@rot.T+a['body_pos_w'][0,i]
  values.append({'collider':path,'body':body,'minimum_z_m':float(world[:,2].min()),'points':len(local)})
 minimum=min(x['minimum_z_m'] for x in values)
 row={'clip':clip,'minimum_all_colliders_z_m':minimum,'passed':minimum>=-1e-7,'colliders':values};rows.append(row)
 print('INITIAL_ALL_COLLIDERS',clip,minimum,row['passed'],flush=True)
report={'passed':all(x['passed'] for x in rows),'clips':rows,'collider_count':31,'scope':'All authored collision mesh vertices / cube corners transformed relative to owning rigid bodies then by actual first-frame Isaac FK. For convex-hull cooking, extrema equal the authored-point extrema. No exact cooked PhysX contact query or later-frame collision-free claim.','physics_steps':0,'ppo_steps':0}
(P/'initial_all_collider_heights.json').write_text(json.dumps(report,indent=2)+'\n')
assert report['passed']
app.close(wait_for_replicator=False)

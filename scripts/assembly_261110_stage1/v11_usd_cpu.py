from pxr import Usd
import json
s=Usd.Stage.Open('assets/assembly_261110_mass_v2/usd/robot.usd')
out={}
for p in Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()):
 path=str(p.GetPath())
 if p.GetTypeName()=='PhysicsRevoluteJoint' or 'foot_terminal/collisions' in path or p.GetTypeName()=='Material':
  out[path]={a.GetName():str(a.Get())[:150] for a in p.GetAuthoredAttributes() if any(k in a.GetName().lower() for k in ['friction','armature','damping','stiffness','scale','orient','translate','size','offset','restitution','torsion','extent'])}
  out[path]['bindings']=[str(x.GetTargets()) for x in p.GetRelationships() if 'material' in x.GetName()]
print(len(out));print(list(out.items())[:1]);print([x for x in out.items() if 'left_foot_terminal/collisions' in x[0]][:3])
json.dump(out,open('validation_artifacts/assembly_261110_v11_physics/usd.json','w'),indent=2)

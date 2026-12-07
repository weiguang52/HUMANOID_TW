from pathlib import Path
import json,itertools,numpy as np
from audit_source_preflight import load,transform
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
links,joints,poses=load(ROOT/'assets/assembly_261110/assembly_261110_30dof_s74x33.urdf');a=json.loads((P/'usd_collider_inventory_v2.json').read_text());signs=np.array(list(itertools.product([-1.,1.],repeat=3)));rows=[]
for side in ['left','right']:
 name=side+'_foot_terminal';c=links[name].find('collision');size=np.fromstring(c.find('geometry/box').get('size'),sep=' ');H=transform(c.find('origin'));expected=(np.c_[signs*size/2,np.ones(8)]@H.T)[:,:3]
 colliders=[x for x in a['foot_colliders'] if name in x['path']];assert len(colliders)==1;g=colliders[0];assert g['type']=='Cube'
 actual=(np.c_[signs*g['size']/2,np.ones(8)]@np.array(g['world_transform'])@np.linalg.inv(np.array(g['body_world_transform'])))[:,:3]
 error=float(np.max(np.min(np.linalg.norm(actual[:,None]-expected[None,:],axis=-1),axis=1)))
 rows.append({'side':side,'dimensions_m':size.tolist(),'max_corner_error_m':error,'passed':error<1e-6,'expected_body_local_corners':expected.tolist(),'actual_body_local_corners':actual.tolist()})
r={'passed':all(x['passed'] for x in rows),'feet':rows,'scope':'All eight authored USD box corners vs URDF relative to their own rigid bodies; not ground contact dynamics','ppo_steps':0};(P/'sole_local_corner_audit.json').write_text(json.dumps(r,indent=2)+'\n');print('SOLE_CORNERS',r['passed'],[(x['side'],x['max_corner_error_m']) for x in rows]);assert r['passed']

from pathlib import Path
import json,math
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'validation_artifacts/assembly_261110_stage0'
a=json.loads((P/'usd_static_audit.json').read_text());c=json.loads((ROOT/'assets/assembly_261110/contract.json').read_text());rows=[]
for j in a['joints']:
 lo,hi=c['limits'][j['name']];actual=[math.radians(j['lower_deg']),math.radians(j['upper_deg'])];err=max(abs(actual[0]-lo),abs(actual[1]-hi));rows.append({'name':j['name'],'expected_rad':[lo,hi],'actual_rad':actual,'max_error_rad':err,'passed':err<1e-6})
r={'passed':all(x['passed'] for x in rows),'joint_count':len(rows),'joints':rows,'scope':'Authored USD angular limits vs pinned C++ float32 bounds; not compiled dynamics'}
(P/'usd_limit_audit.json').write_text(json.dumps(r,indent=2)+'\n');print('USD_LIMITS',r['passed'],len(rows),max(x['max_error_rad'] for x in rows));assert r['passed']

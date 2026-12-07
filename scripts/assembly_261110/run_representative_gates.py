"""Run only issue22 Stage0 gates. No PPO or old training entrypoints."""
from pathlib import Path
import sys,os,json,subprocess,hashlib,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'validation_artifacts/assembly_261110_stage0'
DATA=ROOT.parents[1];DEPS=ROOT.parent/'stage0_dependencies'
UP=ROOT.parent/'tw_retargeting_stage0_14a9a993/IKRetargeting_V3'
collision=DEPS/'Collision_Detection'
expected={}
for filename in ['collision_raw_receipt.json','collision_gzip_receipt.json','collision_range_receipt.json','collision_proxy_receipt.json']:
 if (collision/filename).exists():
  receipt=json.loads((collision/filename).read_text())
  assert receipt['commit']=='43187af3fddf6bf0749723c411bd0d1622859671'
  expected.update({r['path']:r['sha'] for r in receipt['files']})
needed=set()
for n in ['Assembly_261110_bounded05.urdf','Assembly_261110_ik_arm_coarse.urdf']:
 for mesh in ET.parse(collision/'models/Assembly_261110'/n).findall('.//collision/geometry/mesh'):
  needed.add('models/Assembly_261110/'+mesh.get('filename'))
for n in needed:
 assert n in expected,'missing verified resource '+n
 b=(collision/n).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==expected[n]
(P/'collision_resources_verified.json').write_text(json.dumps({'commit':'43187af3fddf6bf0749723c411bd0d1622859671','count':len(needed),'files':[{'path':n,'git_blob_sha':expected[n]} for n in sorted(needed)],'complete':True},indent=2)+'\n')
env=os.environ.copy();env['LD_LIBRARY_PATH']=':'.join(str(p) for p in [DEPS/'tinyxml10/cmeel.prefix/lib',DEPS/'urdf4/cmeel.prefix/lib',DEPS/'pin38/cmeel.prefix/lib',DATA/'conda_envs/env_supermimic/lib'])
cpu=DATA/'conda_envs/env_supermimic/bin/python';isaac=ROOT/'scripts/assembly_261110/python_isaac.sh'
if '--fk-only' in sys.argv:
 rows=json.loads((P/'representative_retarget_run.json').read_text())['clips']
 assert [x['clip'] for x in rows]==['000113','000672','000433','000071']
 for row in rows:
  assert row['exit']==0
  assert hashlib.sha256((P/'retarget_native90'/row['clip']/(row['clip']+'.npy')).read_bytes()).hexdigest()==row['output_sha256']
  assert hashlib.sha256((DEPS/'build_native38/tw_retarget').read_bytes()).hexdigest()==row['binary_sha256']
  assert hashlib.sha256((UP/'configs/self_collision_guard_quality.json').read_bytes()).hexdigest()==row['frozen_profile_sha256']
else:
 rows=[]
 for source in json.loads((P/'representative_source_manifest.json').read_text())['sources']:
  clip=source['id'];folder=P/'retarget_native90'/clip
  assert hashlib.sha256(Path(source['source_path']).read_bytes()).hexdigest()==source['sha256']
  assert not folder.exists(),'fresh output required '+str(folder)
  cmd=[str(cpu),str(UP/'tools/run_selected.py'),'--input',source['source_path'],'--out',str(folder),'--binary',str(DEPS/'build_native38/tw_retarget'),'--guard','off','--trace']
  with (P/(clip+'_retarget.log')).open('w') as log:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
  row={'clip':clip,'command':cmd,'exit':r.returncode,'native_commit':'14a9a99391fd279703379105a0b4661afea527f1','binary_sha256':hashlib.sha256((DEPS/'build_native38/tw_retarget').read_bytes()).hexdigest(),'frozen_profile_sha256':hashlib.sha256((UP/'configs/self_collision_guard_quality.json').read_bytes()).hexdigest(),'collision_avoidance':True,'guard_enabled':False,'physics_steps':0,'ppo_steps':0}
  result=folder/(clip+'.npy')
  if result.exists():row['output_sha256']=hashlib.sha256(result.read_bytes()).hexdigest()
  rows.append(row)
  (P/'representative_retarget_run.json').write_text(json.dumps({'clips':rows,'ppo_steps':0},indent=2)+'\n')
  print('NATIVE_CLIP',clip,r.returncode,flush=True)
 assert all(x['exit']==0 for x in rows)
for cmd,logname in [
 ([str(isaac),str(ROOT/'scripts/assembly_261110/pin_motion_fk.py')],'pin_motion_fk.log'),
 *[([str(cpu),str(ROOT/'scripts/assembly_261110/audit_motion_cpu_fk.py'),x['clip']],x['clip']+'_cpu_motion_fk.log') for x in rows],
 ([str(isaac),str(ROOT/'scripts/assembly_261110/export_motion_isaac_fk.py')],'representative_motion_isaac.log'),
 ([str(isaac),str(ROOT/'scripts/assembly_261110/audit_initial_collision_heights.py')],'initial_all_colliders.log')]:
 with (P/logname).open('w') as log:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
 print('GATE',logname,r.returncode,flush=True)
 assert r.returncode==0,logname
for row in rows:
 assert json.loads((P/'motions50'/(row['clip']+'_cpu_audit.json')).read_text())['passed_cpu']
 assert json.loads((P/'motions50'/(row['clip']+'_isaac_audit.json')).read_text())['passed']
assert json.loads((P/'representative_motion_isaac_audit.json').read_text())['passed']
assert json.loads((P/'initial_all_collider_heights.json').read_text())['passed']
print('REPRESENTATIVE_PIPELINE_FINISHED_PPO_0',flush=True)

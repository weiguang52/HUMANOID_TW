from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
from pathlib import Path
import json,hashlib
from pxr import UsdUtils
R=Path(__file__).resolve().parents[2]
layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(R/'assets/assembly_261110/usd/robot.usd'))
sdk=Path('/root/gpufree-data/isaacsim/kit/mdl/core/Base')
builtin=[{'module':str(x),'sdk_file':str(sdk/str(x)),'sha256':hashlib.sha256((sdk/str(x)).read_bytes()).hexdigest()} for x in unresolved if str(x)=='OmniPBR.mdl' and (sdk/str(x)).is_file()]
missing=[str(x) for x in unresolved if str(x) not in {r['module'] for r in builtin}]
report={'scope':'USD layer/external geometry dependencies and installed SDK MDL availability, not shader compilation','builtin_mdl':builtin,'unresolved_external':missing,'layers':[str(Path(x.realPath).relative_to(R)) for x in layers if x.realPath],'assets':[str(x) for x in assets],'unresolved':[str(x) for x in unresolved],'passed':not missing,'physics_steps':0,'ppo_steps':0}
(R/'validation_artifacts/assembly_261110_stage0/usd_dependency_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('USD_DEPENDENCIES',report,flush=True)
assert report['passed']
app.close(wait_for_replicator=False)

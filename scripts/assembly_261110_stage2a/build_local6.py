"""Generate isolated Step 6 from pinned 3b. Run with python_cpu.sh."""
from pathlib import Path
import hashlib, subprocess
import numpy as np
from scipy.spatial.transform import Rotation

src=Path("scripts/assembly_261110_stage2a")
dest=src.with_name("assembly_261110_local6")
base="f2977db12f751dc84acdeb4d497f03435f3f2ce0"
out=Path("validation_artifacts/assembly_261110_stage2a_step6")
orig=out.with_name("assembly_261110_stage2a_step3b")/"walk/kick.npz"
assert hashlib.sha256(orig.read_bytes()).hexdigest()=="fd69ae704063ac61c8e00215c9bdc3bf32fc3b5091102e38feaad2a2353c4efe"
subprocess.run(["git","diff","--quiet",base,"--","assets/assembly_261110_mass_v2","source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110","scripts/assembly_261110_stage1"],check=True)
dest.mkdir(exist_ok=True)
w=out/"walk"
w.mkdir(exist_ok=True,parents=True)
assert not (w/"train.log").exists()
a=dict(np.load(orig))
r=a["root"]
rot=Rotation.from_quat(r[:,[4,5,6,3]]).inv()
g=rot.apply([0,0,-1])
v=rot.apply(r[:,7:10])
omega=rot.apply(r[:,10:13])
a["local_keys"]=rot.as_matrix() @ (a["keys"]-r[:,None,:3]).transpose(0,2,1)
a["local_keys"]=a["local_keys"].transpose(0,2,1)
a["target"]=np.column_stack((a["target"][:,:120],g,r[:,2],v,omega))
assert a["target"].shape==(347,130) and np.isfinite(a["target"]).all()
assert np.isfinite(a["local_keys"]).all() and np.allclose(np.linalg.norm(g,axis=1),1)
assert 0<abs(v).max()<1 and 0<abs(omega).max()<3
for name,x in zip(("gravity","velocity","omega"),(g,v,omega)):
    print(name,x.min(0),x.max(0))
np.savez(w/"kick.npz",**a)
digest=hashlib.sha256((w/"kick.npz").read_bytes()).hexdigest()
for file in "mimic.py run.py playback.py replay.py align.py derive.py support.py kick_metrics.py verify_step3b.py walk_train.sh walk_probe.sh metrics3b.sh".split():
    s=subprocess.check_output(["git","show",f"{base}:{src/file}"]).decode().replace(str(src),str(dest)).replace("assembly_261110_stage2a_step3b",out.name)
    if file=="walk_probe.sh":
        s=s.replace('bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/walk_input.py"',f'echo "{digest}  $O/kick.npz" | sha256sum -c -')
    if file=="mimic.py":
        s=s.replace('"keys","target"','"local_keys","target"')
        s=s[:s.index("def errors(")]+(src/"local6_terms.py").read_text()+"\n"+s[s.index("def end("):]
    if file=="run.py":
        s=s.replace("==221","==226").replace("==224","==229").replace("save_interval = 2000","save_interval = 500").replace("iterations=2500","iterations=3000")
    if file in ("align.py","replay.py"):
        s=s.replace("288","293")
    if file=="verify_step3b.py":
        s=s.replace("(2500,347)","(3000,347)")
    if file=="walk_train.sh":
        s=s.replace("TRAIN_OK 2499","TRAIN_OK 2999")
    (dest/file).write_text(s)

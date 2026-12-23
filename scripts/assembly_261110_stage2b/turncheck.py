"""CPU audit of the original 60 walking candidates at 0.45x."""
import sys,json,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).parent
H=Path("validation_artifacts/assembly_261110_stage2b_step1")
B=H.with_name("assembly_261110_stage2a_step3a")
for name in ("walk","travel","derive"):
    text=subprocess.check_output(["git","show",f"f2977db1:scripts/assembly_261110_stage2a/{name}.py"]).decode()
    (D/(name+".py")).write_text(text.replace(B.name,H.name))
p=D/"walk.py"
p.write_text(p.read_text().replace("if passed:np.savez_compressed","if abs(v).max()<6.5:np.savez_compressed"))
import walk as w
assert w.C==H
for path in sorted(map(Path,(H/"turnlist").read_text().splitlines()),key=lambda p:p.stem not in ("005112","001828","008293")):
    raw=H/"raw"/path.name
    if not raw.exists(): print(json.dumps(dict(id=path.stem,error="missing")));continue
    try:
        r=w.test(path,.45)
        if r["speed"]<6.5:
            x=np.load(H/f"{path.stem}_0.45.npz")
            assert all(np.isfinite(x[k]).all() for k in x.files)
            root=x["root"]
            rot=Rotation.from_quat(root[:,[4,5,6,3]]).inv()
            v=rot.apply(root[:,7:10])
            wz=rot.apply(root[:,10:])[:,2]
            cmd=np.column_stack((v,wz))
            r.update(n=len(root),lo=cmd.min(0).tolist(),hi=cmd.max(0).tolist(),turn=float(wz.sum()*.02),clean=bool(r["overlap"]==0 and r["zmax"]<2 and r["speed"]<4.5 and r["zmin"]>=0 and v[:,1].max()<=.21 and abs(wz).max()<=.45))
    except ValueError as e:r=dict(error=str(e))
    print(json.dumps(dict(id=path.stem,**r)),flush=True)

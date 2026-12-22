"""Pinned 3b pipeline with a separate output tree for issue 24."""
from pathlib import Path
import subprocess,sys
src=Path("scripts/assembly_261110_stage2a")
dest=src.with_name("assembly_261110_slow7")
base="f2977db12f751dc84acdeb4d497f03435f3f2ce0"
out=Path("validation_artifacts/assembly_261110_stage2a_step7")
orig=out.with_name("assembly_261110_stage2a_step3a")
assert not (out/"walk/train.log").exists()
subprocess.run(["git","diff","--quiet",base,"--","assets/assembly_261110_mass_v2","source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110","scripts/assembly_261110_stage1"],check=True)
dest.mkdir(exist_ok=True)
(out/"walk").mkdir(exist_ok=True,parents=True)
(out/"raw").mkdir(exist_ok=True)
raw=out/"raw/001828.npy"
if not raw.exists():
    raw.symlink_to((orig/"raw/001828.npy").resolve())
def read(file):
    return subprocess.check_output(["git","show",f"{base}:{src/file}"]).decode().replace(str(src),str(dest)).replace("assembly_261110_stage2a_step3b",out.name).replace(orig.name,out.name)
for file in ("walk.py","derive.py","travel.py"):
    (dest/file).write_text(read(file))
sys.path.insert(0,str(dest))
import walk as w
import numpy as np
import json
path=next(Path(x) for x in (orig/"list").read_text().splitlines() if x.endswith("/001828.npy"))
for rate in (.7,.45):
    result=w.test(path,rate)
    print(rate,result,flush=True)
    assert result["passed"]
    x=np.load(out/f"001828_{rate}.npz")
    if rate==.7:
        for k in ("root","q","xyz"):
            np.testing.assert_array_equal(x[k],np.load(orig/"001828_0.7.npz")[k])
    from scipy.spatial.transform import Rotation
    from scipy.spatial import ConvexHull
    r=x["root"]
    n=len(r)
    rot=Rotation.from_quat(r[:,[4,5,6,3]]).inv()
    lat=abs(rot.apply(x["xyz"].mean(2)[:,1]-x["xyz"].mean(2)[:,0])[:,0])*1000
    count=int((lat<42).sum())
    offsets=[]
    for i,feet in enumerate(x["xyz"]):
        h=feet[:,:,2].min(1)
        j=int(h.argmin())
        if h[1-j]<=.002:
            continue
        w.d.qpos[:7]=r[i,:7]
        w.d.qpos[w.qa]=x["q"][i]
        w.mj.mj_forward(w.m,w.d)
        p=w.d.subtree_com[0,:2]
        poly=feet[j,:,:2]
        poly=poly[ConvexHull(poly).vertices]
        edge=np.roll(poly,-1,axis=0)-poly
        v=p-poly
        dist=np.linalg.norm(v-edge*np.clip((v*edge).sum(1)/(edge**2).sum(1),0,1)[:,None],axis=1).min()
        inside=(edge[:,0]*v[:,1]>=edge[:,1]*v[:,0]).all()
        offsets.append((-1 if inside else 1)*dist*1000)
    result.update(frames=n,seconds=(n-1)/50,near42=count,peak_joint=w.names[abs(np.gradient(x["q"],.02,axis=0)).max(0).argmax()],
                  torque_fraction=1-result["speed"]/6.5,single=len(offsets),outside=int((np.array(offsets)>0).sum()),
                  signed_mm_min_median_max=np.percentile(offsets,[0,50,100]).tolist())
    for name,z in (("v",rot.apply(r[:,7:10])),("omega",rot.apply(r[:,10:]))):
        result[name]=[z.min(0).tolist(),z.max(0).tolist()]
    (out/f"physical{rate}.json").write_text(json.dumps(result,indent=2))
    print(n,count,result["outside"],result["signed_mm_min_median_max"],result["v"])
assert n<1000
for file in "mimic.py run.py playback.py replay.py align.py support.py kick_metrics.py verify_step3b.py walk_train.sh walk_probe.sh metrics3b.sh walk_input.py".split():
    s=read(file).replace("001828_0.7.npz","001828_0.45.npz").replace("347",str(n)).replace("SEPARATION 33 ",f"SEPARATION {count} ").replace("save_interval = 2000","save_interval = 500")
    if file=="run.py":
        s=s.replace('    cfg.seed = 42','    assert cfg.episode_length_s >= 12\n    cfg.seed = 42')
    if file=="mimic.py":
        assert s==read(file)
    (dest/file).write_text(s)

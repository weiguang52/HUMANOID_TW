"""Both swing sides, with the Step 8 clearance thresholds."""
from pathlib import Path
import sys,json
import numpy as np
import mujoco as mj
sys.path.insert(0,"scripts/assembly_261110_stage2b_sole")
from derive import geometry,m,d
out=Path(sys.argv[1])
qa=[m.joint(n).qposadr[0] for n in np.load(out/"kick.npz")["names"]]
result={}
for name in ("isaac","states"):
    rows=np.load(out/(name+".npy"))
    assert np.isfinite(rows).all()
    gap=[]
    for row in rows:
        if name=="isaac":
            d.qpos[:7]=row[:7]
            d.qpos[qa]=row[7:37]
        else:
            d.qpos[:]=row
        mj.mj_forward(m,d)
        gap.append(geometry()[:,:,2].min(1)*1000)
    z=np.array(gap)
    swing=(z>10)&(z[:,::-1]<=2)
    side=np.where(swing[:,0],"L",np.where(swing[:,1],"R",""))
    seq="".join(side[side!=""])
    result[name]=dict(seconds=(len(z)-1)*.02,peak_mm=z.max(0).tolist(),swing_frames=swing.sum(0).tolist(),alternations=sum(i!=j for i,j in zip(seq,seq[1:])))
print(json.dumps(result,indent=2))

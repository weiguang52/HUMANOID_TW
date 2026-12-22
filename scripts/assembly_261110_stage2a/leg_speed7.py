import numpy as np
from pathlib import Path
out=Path("validation_artifacts/assembly_261110_stage2a_step7")
names=np.load(out/"walk/kick.npz")["names"]
legs=np.r_[0:12,28:30]
for rate in (.7,.45):
    q=np.load(out/f"001828_{rate}.npz")["q"]
    speed=np.abs(np.gradient(q,.02,axis=0))[:,legs].max(0)
    print(rate,names[legs[speed.argmax()]],speed.max(),1-speed.max()/6.5)

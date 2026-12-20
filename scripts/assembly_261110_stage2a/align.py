from replay import run
# Zero-update policy: stop after the first observation/action comparison.
import replay
import numpy as np
import torch
import json
meta=json.loads((replay.out/"contract.json").read_text())
a=replay.a
d=replay.d
d.qpos[:7]=a["root"][0,:7]
d.qpos[replay.qa]=a["q"][0]
d.qvel[replay.da]=a["v"][0]
d.qvel[:6]=a["root"][0,7:]
replay.mj.mj_forward(replay.m,d)
sensor=replay.sense(replay.m,d,replay.qa,replay.da)
adapter=replay.Adapter(replay.names,meta["default"],meta["limits"],sensor)
adapter.applied=sensor[6:36].copy()
obs=adapter.observation(sensor,a["target"][0],0)[:-2]
policy=torch.jit.load(str(replay.out/"policy.pt"),map_location="cpu").eval()
raw=policy(torch.tensor(obs)[None])[0].detach().numpy()
row=np.load(replay.out/"isaac.npy")[0]
errors=[abs(obs-row[67:288]).max(),abs(raw-row[288:]).max()]
print(errors)
assert max(errors)<1e-6

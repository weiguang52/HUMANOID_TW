from replay import run
# Zero-update policy: stop after the first observation/action comparison.
import replay
import numpy as np
import torch
import json
meta=json.loads((replay.out/"contract.json").read_text())
a=replay.a
d=replay.d
sensor,adapter=replay.start(meta)
obs=replay.observe(adapter,sensor,0)
policy=torch.jit.load(str(replay.out/"policy.pt"),map_location="cpu").eval()
raw=policy(torch.tensor(obs)[None])[0].detach().numpy()
row=np.load(replay.out/"isaac.npy")[0]
errors=[abs(obs-row[67:232]).max(),abs(raw-row[232:]).max()]
print(errors)
assert max(errors)<1e-4

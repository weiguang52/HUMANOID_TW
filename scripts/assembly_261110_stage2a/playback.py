"""Deterministic rollout, one environment, no post-reset samples."""
import json
import numpy as np
import torch
from tensordict import TensorDict
from mimic import OUT,LAST,rt

@torch.inference_mode()
def evaluate(base,wrapped,runner):
    policy = runner.get_inference_policy(device=base.device)
    runner.export_policy_to_jit(str(OUT),filename="policy.pt")
    a = base.scene["robot"]
    ids = rt.joint_ids(base)
    servo = a.actuators["servo"]
    order = [servo.joint_names.index(n) for n in rt.NAMES]
    meta = dict(default=a.data.default_joint_pos[0,ids].tolist(),
                limits=a.data.joint_pos_limits[0,ids].tolist(),names=rt.NAMES)
    (OUT/"contract.json").write_text(json.dumps(meta))
    obs,_ = base.reset()
    assert base.start_frame.item()==0
    rows = []
    for i in range(LAST+1):
        raw = policy(TensorDict(obs,batch_size=[1],device=base.device))
        assert torch.isfinite(raw).all()
        rows.append(torch.cat([a.data.root_pos_w-base.scene.env_origins,a.data.root_quat_w,
                               a.data.joint_pos[:,ids],servo.applied_effort[:,order],
                               obs["policy"],raw],1)[0].cpu().numpy())
        if i==LAST:
            break
        obs,_,term,trunc,_ = base.step(raw.clamp(-1,1))
        if (term|trunc).any():
            break
    np.save(OUT/"isaac.npy",rows)
    print("PLAY_OK",len(rows),flush=True)

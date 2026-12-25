"""Deterministic rollout, one environment, no post-reset samples."""
import json
import numpy as np
import torch
from tensordict import TensorDict
from mimic import OUT,LAST,rt

@torch.inference_mode()
def evaluate(base,wrapped,runner,align=False):
    policy = runner.get_inference_policy(device=base.device)
    if align or not (OUT/"policy.pt").exists():
        runner.export_policy_to_jit(str(OUT),filename="policy.pt")
    a = base.scene["robot"]
    ids = rt.joint_ids(base)
    servo = a.actuators["servo"]
    order = [servo.joint_names.index(n) for n in rt.NAMES]
    meta = dict(root=a.data.default_root_state[0].tolist(),default=a.data.default_joint_pos[0,ids].tolist(),
                limits=a.data.joint_pos_limits[0,ids].tolist(),names=rt.NAMES)
    (OUT/"contract.json").write_text(json.dumps(meta))
    obs,_ = base.reset()
    assert base.start_frame.item()==0
    from unitree_rl_lab.tasks.locomotion.robots.assembly261110.rewards import foot_ids
    foot = foot_ids(base)[1]
    forces = []
    stop = {"time_s": None, "terms": []}
    rows = []
    for i in range(LAST+1):
        fz = base.scene["contact_forces"].data.net_forces_w[0,foot,2]
        assert torch.isfinite(fz).all()
        forces.append([i*.02,*fz.tolist()])
        raw = policy(TensorDict(obs,batch_size=[1],device=base.device))
        assert torch.isfinite(raw).all()
        rows.append(torch.cat([a.data.root_pos_w-base.scene.env_origins,a.data.root_quat_w,
                               a.data.joint_pos[:,ids],servo.applied_effort[:,order],
                               obs["policy"],raw],1)[0].cpu().numpy())
        if align or i==LAST:
            break
        obs,_,term,trunc,_ = base.step(raw.clamp(-1,1))
        if (term|trunc).any():
            # The returned observation is already reset. Only retain the
            # termination manager's flags for this step, never the reset pose.
            tm = base.termination_manager
            stop["time_s"] = (i+1)*base.step_dt
            stop["terms"] = [key for key in tm.active_terms if tm.get_term(key)[0].item()]
            break
    if not align:
        (OUT/"isaac_stop.json").write_text(json.dumps(stop,indent=2))
    np.savetxt(OUT/"isaac_fz.csv",forces,delimiter=",",header="time,left_N,right_N")
    np.save(OUT/"isaac.npy",rows)
    print("PLAY_OK",len(rows),flush=True)

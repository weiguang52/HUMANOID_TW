from pathlib import Path
import subprocess,hashlib
import numpy as np
from scipy.spatial.transform import Rotation

src=Path("scripts/assembly_261110_stage2a")
dest=src.with_name("assembly_261110_ex8")
dest.mkdir(exist_ok=True)
out=Path("validation_artifacts/assembly_261110_stage2a_step8/walk")
out.mkdir(exist_ok=True,parents=True)
assert not (out/"train.log").exists()
ref=out.parent.with_name("assembly_261110_stage2a_step7")/"walk/kick.npz"
assert hashlib.sha256(ref.read_bytes()).hexdigest()=="354782d01e5dea99e9bddaa0a6381ffe1fca7b49d9ff707dcd18f2cb1186e172"
a=dict(np.load(ref))
r=a["root"]
rot=Rotation.from_quat(r[:,[4,5,6,3]]).inv()
v=rot.apply(r[:,7:10])
# Native +Y forward, -X left. Stage 1 command order is forward, left, yaw.
a["cmd"]=np.column_stack((v[:,1],-v[:,0],rot.apply(r[:,10:])[:,2]))
a["future"]=a["target"][:,:120].reshape(539,4,30)[:,:,12:28].reshape(539,64)
assert list(a["bodies"][-2:])==["left_hand","right_hand"]
a["hands"]=np.einsum("nij,nkj->nki",rot.as_matrix(),a["keys"][:,-2:]-r[:,None,:3])
np.savez(out/"kick.npz",**a)
for file in "mimic.py run.py playback.py replay.py align.py support.py kick_metrics.py verify_step3b.py walk_train.sh walk_probe.sh metrics3b.sh derive.py".split():
    s=subprocess.check_output(["git","show",f"f2977db1:{src/file}"]).decode().replace(str(src),str(dest)).replace("assembly_261110_stage2a_step3b",out.parent.name).replace("347","539").replace("288","232")
    if file=="mimic.py":
        s=s[:s.index("def targets")]+(src/"exbody/task.py").read_text()
    if file=="walk_probe.sh":
        s=s.replace('bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/walk_input.py"','test -s "$O/kick.npz"')
    if file=="walk_train.sh":
        s=s.replace("2499","2999")
    if file=="verify_step3b.py":
        s=s.replace("2500,539","3000,539").replace("SEPARATION 33 ","SEPARATION 0 ").replace('assembly_261110_stage2a_step3a" / "001828_0.7.npz','assembly_261110_stage2a_step7" / "001828_0.45.npz')
    if file=="run.py":
        s=s.replace("iterations=2500","iterations=3000").replace("agent.save_interval = 2000","agent.save_interval = 500\n    agent.algorithm.symmetry_cfg = None")
        s=s.replace('assert torch.allclose(robot.data.joint_pos[:,ids],base.ref["q"],atol=1e-5)','''expected=robot.data.default_joint_pos[:,ids].clone()
        expected[:,12:28]=base.ref["q"][:,12:28]
        assert torch.allclose(robot.data.joint_pos[:,ids],expected,atol=1e-5)
        assert torch.allclose(obs["policy"][:,6:9],base.ref["cmd"])
        assert torch.allclose(obs["policy"][:,-64:],base.ref["future"])
        assert not sep.any()
        weights={k:base.reward_manager.get_term_cfg(k).weight for k in base.reward_manager.active_terms}
        assert "upper_deviation" not in weights and weights["linear"]==3.5 and weights["yaw"]==2.65
        assert set(base.termination_manager.active_terms)=={"tilt","low","torso_contact","end"}
        print("WEIGHTS",json.dumps(weights),flush=True)''').replace("==221","==165").replace("==224","==168")
    if file=="playback.py":
        s=s.replace('meta = dict(default=', 'meta = dict(root=a.data.default_root_state[0].tolist(),default=')
    if file=="replay.py":
        s=s[:s.index("    d.qpos[:7],d.qpos[qa]")]+'''    delayed,adapter = start(meta)
'''+s[s.index("    states,rows"):]
        s=s.replace("def run(observer=None):",(src/"exbody/start.py").read_text()+"\n@torch.inference_mode()\ndef run(observer=None):")
        s=s.replace('adapter.observation(delayed,ref,i)[:-2]','observe(adapter,delayed,i)').replace('target = np.clip(a["q"][i+1]', 'target = adapter.action(raw)\n        target[upper] = np.clip(a["q"][i+1]').replace('*adapter.scale,*adapter.limits.T)','*adapter.scale,*adapter.limits.T)[upper]')
    if file=="align.py":
        s=s[:s.index("d.qpos")]+'''sensor,adapter=replay.start(meta)
obs=replay.observe(adapter,sensor,0)
'''+s[s.index("policy=torch"):]
    if file=="kick_metrics.py":
        s=s.replace("    for row in states:","    hand=[]\n    for row in states:").replace("        tilt.append",'''        base=d.body("base_link")
        hand.append([(d.body(k).xpos-base.xpos)@base.xmat.reshape(3,3) for k in ("left_hand","right_hand")])
        tilt.append''').replace("    n = len(z)",'''    n = len(z)
    result[engine]["hands_mm"]= (1000*np.linalg.norm(hand-a["hands"][:n],axis=2).mean(0)).tolist()''')
    if file=="verify_step3b.py":
        s=s.replace('pose[0,:7],ref["root"][0,:7]','pose[0,:7],json.loads((path/"contract.json").read_text())["root"][:7]')
    (dest/file).write_text(s)

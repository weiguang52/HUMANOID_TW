"""Final-only zero-shot replay and rendering. No state feedback beyond delayed sensors."""
import os
os.environ["MUJOCO_GL"]="egl"
from pathlib import Path
import sys,json,hashlib
import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"assembly_261110_stage1"))
from diagnostic_s2s_probe import sense,ServoBank,ActuationParams
from s2s_adapter import Adapter,Delay,rotation

CASE = os.getenv("TW_CLIP")
KICK = CASE in ("000433","kick_xy025","walk1828")
out = Path("validation_artifacts/assembly_261110_stage2a_smoke")
out = out.with_name("assembly_261110_stage2a_step2") if KICK else out
if CASE in ("kick_xy025","walk1828"):
    out = out.with_name("assembly_261110_stage2b_step4b")/os.environ["EVAL_CLIP"]
modeldir = Path("validation_artifacts")/"assembly_261110_v20_phase_gate_yaw235/mujoco"
a = np.load(out/("kick.npz" if KICK else "wave.npz"))
names = a["names"].tolist()
legs = np.r_[0:12,28:30]
upper = np.arange(12,28)
bank = ServoBank(names,ActuationParams())
assert np.allclose(bank.stall[legs],.6) and np.allclose(bank.stall[upper],.3)
assert np.allclose(bank.w0,6.5) and np.allclose(bank.kp_u,1/np.deg2rad(4))
m = mj.MjModel.from_xml_path(str(modeldir/"robot.xml"))
m.opt.timestep = .001
d = mj.MjData(m)
qa = [m.joint(n).qposadr[0] for n in names]
da = [m.joint(n).dofadr[0] for n in names]

def metrics(rows):
    assert np.isfinite(rows).all()
    error = abs(rows[:,7:37]-a["q"][:len(rows)])
    sat = abs(rows[1:,37:67]) >= bank.stall-1e-6
    return dict(seconds=(len(rows)-1)*.02,completion=(len(rows)-1)/(len(a["q"])-1),
                lower_mae=float(error[:,legs].mean()),upper_mae=float(error[:,upper].mean()),
                max_tilt_deg=float(np.degrees(np.arccos(np.clip(1-2*(rows[:,4:6]**2).sum(1),-1,1))).max()),
                max_xy_mm=float(np.linalg.norm(rows[:,:2],axis=1).max()*1000),
                lower_stall=float(sat[:,legs].mean()),upper_stall=float(sat[:,upper].mean()))

def render(states):
    vis = mj.MjModel.from_xml_path(str(modeldir/"robot_colored.xml"))
    data = mj.MjData(vis)
    option = mj.MjvOption()
    option.geomgroup[2:] = 0
    with mj.Renderer(vis,height=600,width=800) as renderer:
        for view,az in (("front",180),("side",-90)):
            cam = mj.MjvCamera()
            cam.lookat[:] = [0,0,.24]
            cam.distance,cam.azimuth,cam.elevation = 1.03,az,-9
            with imageio.get_writer(out/(view+".mp4"),fps=50,codec="libx264",macro_block_size=1,
                                    pixelformat="yuv420p",quality=8) as video:
                for state in states:
                    if CASE=="walk1828":
                        cam.lookat[:2] = state[:2]
                    data.qpos[:] = state
                    mj.mj_forward(vis,data)
                    renderer.update_scene(data,camera=cam,scene_option=option)
                    video.append_data(renderer.render())

@torch.inference_mode()
def start(meta):
    d.qpos[:7]=meta["root"][:7]
    d.qpos[qa]=meta["default"]
    d.qpos[np.asarray(qa)[upper]]=a["q"][0,upper]
    d.qvel[:]=0
    d.qvel[np.asarray(da)[upper]]=a["v"][0,upper]
    mj.mj_forward(m,d)
    sensor=sense(m,d,qa,da)
    adapter=Adapter(names,meta["default"],meta["limits"],sensor,gate_phase=True)
    adapter.applied=sensor[6:36].copy()
    adapter.command=Delay(10,adapter.applied)
    return sensor,adapter


def observe(adapter,sensor,i):
    return np.r_[adapter.observation(sensor,a["cmd"][i],i),a["future"][i]].astype(np.float32)

@torch.inference_mode()
def run(observer=None):
    meta = json.loads((out/"contract.json").read_text())
    assert meta["names"]==names
    isaac = np.load(out/"isaac.npy")
    policy = torch.jit.load(str(out/"policy.pt"),map_location="cpu").eval()
    delayed,adapter = start(meta)
    states,rows = [],[]
    tau = np.zeros(30)
    sole = {m.geom(k+"_sole_box").id for k in ("left","right")}
    contacts = ticks = 0
    failure = None
    reasons = []
    for i,ref in enumerate(a["target"]):
        states.append(d.qpos.copy())
        if observer is not None:
            observer(i,d)
        rows.append(np.r_[d.qpos[:7],d.qpos[qa],tau])
        if i==len(a["q"])-1:
            break
        obs = observe(adapter,delayed,i)
        raw = policy(torch.tensor(obs)[None])[0].numpy()
        if i==0:
            print("initial obs/action max error",abs(obs-isaac[0,67:232]).max(),abs(raw-isaac[0,232:]).max(),flush=True)
            assert np.allclose(obs,isaac[0,67:232],atol=1e-4)
            assert np.allclose(raw,isaac[0,232:],atol=1e-4)
        target = adapter.action(raw)
        target[upper] = np.clip(a["q"][i+1]+np.clip(raw,-1,1)*adapter.scale,*adapter.limits.T)[upper]
        for tick in range(20):
            adapter.applied = adapter.command.push(target)
            tau = bank.torque(adapter.applied,d.qpos[qa],d.qvel[da])
            d.qfrc_applied[da] = tau
            mj.mj_step(m,d)
            delayed = adapter.sensor.push(sense(m,d,qa,da))
            ticks += 1
            contacts += int(any({c.geom1,c.geom2}==sole for c in d.contact))
            if d.qpos[2]<.14 or rotation(d.qpos[3:7])[2,2]<np.cos(.8):
                if d.qpos[2]<.14:
                    reasons.append("low")
                if rotation(d.qpos[3:7])[2,2]<np.cos(.8):
                    reasons.append("tilt")
                failure = d.time
                break
        if failure is not None:
            break
    if observer is not None:
        np.testing.assert_allclose(states,np.load(out/"states.npy"),atol=1e-7,rtol=0)
        return
    np.save(out/"states.npy",states)
    result = dict(isaac=metrics(isaac),mujoco=metrics(np.array(rows)),sole_contact_ticks=contacts,
                  ticks=ticks,failure_s=failure,failure_terms=reasons)
    print(result,flush=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    if os.getenv("ZERO_ONLY")=="1":
        return
    render(states)
    for path in [out/"model_final.pt",out/"policy.pt",out/"front.mp4",out/"side.mp4"]:
        print(path.name,hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=="__main__":
    run()

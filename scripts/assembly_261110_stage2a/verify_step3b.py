"""Read-only audit of Step 2A-3b final rollouts, without loading a policy."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "validation_artifacts"
STEP = ROOT / "assembly_261110_stage2a_step3b"
BASE = ROOT / "assembly_261110_stage2a_step2"
WALK = ROOT / "assembly_261110_stage2a_step3a" / "001828_0.7.npz"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_train(path, updates):
    audit = [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines()]
    assert len(audit) == updates
    for i, row in enumerate(audit, 1):
        assert row["control_step"] == 24*i and row["physics_tick"] == 480*i
        assert all(row["finite_"+k] for k in ("action","state","observation","reward"))
        assert row["max_normalized_torque"] <= 1.000001
        assert abs(row["sensor_delay_ms_max"]-5) < 1e-5
        assert abs(row["command_delay_ms_max"]-10) < 1e-5
    assert f"TRAIN_OK {updates-1}" in (path/"train.log").read_text()
    assert (path/"model_final.pt").stat().st_mtime_ns <= (path/"policy.pt").stat().st_mtime_ns
    return {"updates":updates,"max_stall_ratio":max(x["max_normalized_torque"] for x in audit)}


def verify_video(file, frames):
    meta = json.loads(subprocess.check_output([
        "ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=codec_name,nb_read_frames,avg_frame_rate,width,height",
        "-of","json",str(file)]))["streams"][0]
    assert (meta["codec_name"], int(meta["nb_read_frames"]), meta["avg_frame_rate"]) == ("h264",frames,"50/1")
    assert (meta["width"],meta["height"]) == (800,600)
    # Detect blank or frozen exports on the server without writing image files.
    raw = subprocess.check_output(["ffmpeg","-xerror","-v","error","-i",str(file),
        "-vf","scale=160:120","-f","rawvideo","-pix_fmt","rgb24","pipe:1"])
    rgb = np.frombuffer(raw,np.uint8).reshape(frames,120,160,3).astype(float)
    assert np.min(rgb.std((1,2,3))) > 1
    return {"frames":frames,"changed_pixels":int((np.ptp(rgb,axis=0).max(2)>20).sum())}


def lift_stats(rows):
    # First right sole clearance >10 mm, matching the previous low-kick audit.
    indices = np.flatnonzero(rows["right_gap_mm"]>10)
    if len(indices)==0:
        return None
    i = int(indices[0])
    f = rows[max(1,i-10):i]
    l = f["left_Fz"].sum()
    total = l+f["right_Fz"].sum()
    fields = ("t","lat_mm","fore_mm","outside_lat_mm","outside_fore_mm","left_share","right_gap_mm")
    summary = {k:float(rows[k][i]) if np.isfinite(rows[k][i]) else None for k in fields}
    summary["pre_samples"] = len(f)
    summary["pre_left_fraction"] = float(l/total) if total>1e-5 else None
    return summary


def verify(case):
    path = STEP/case
    is_walk = case == "walk"
    updates, count = (2500,347) if is_walk else (2000,147)
    ref = np.load(path/"kick.npz")
    assert len(ref["q"])==count and ref["xyz"][...,2].min()>0
    if is_walk:
        source = np.load(WALK)
        for k in ("q","root","xyz"):
            np.testing.assert_array_equal(source[k],ref[k])
        log = (path/"probe.log").read_text()
        assert "NOMINAL_OK" in log and "SEPARATION 33 " in log and "PROBE_OK 347" in log
    else:
        assert sha(path/"kick.npz")==sha(BASE/"kick.npz")
        assert "PROBE_OK 147" in (path/"check.log").read_text()
    audit = verify_train(path,updates)
    result = json.loads((path/"final.json").read_text())
    stop = json.loads((path/"isaac_stop.json").read_text())
    assert (path/"exit").read_text().strip()=="0"
    for name in ("model_final.pt","policy.pt","front.mp4","side.mp4"):
        assert sha(path/name)==result[name]
    assert 0 <= result["sole_contact_ticks"] <= result["ticks"]
    for name in ("front.mp4","side.mp4"):
        audit[name]=verify_video(path/name,result["mujoco"]["frames"])
    isaac = np.load(path/"isaac.npy")
    states = np.load(path/"states.npy")
    assert np.isfinite(isaac).all() and np.isfinite(states).all()
    forces = np.loadtxt(path/"isaac_fz.csv",delimiter=",",ndmin=2)
    assert forces.shape == (len(isaac),3) and np.isfinite(forces).all()
    np.testing.assert_allclose(forces[:,0],np.arange(len(isaac))*.02)
    # Spot check full-rate force capture against the existing every-24-step log.
    for line in (path/"play.jsonl").read_text().splitlines():
        row=json.loads(line)
        i=row["control_step"]
        if i<len(isaac):
            np.testing.assert_allclose(forces[i,1:],row["mean_terminal_foot_Fz_N"],atol=1e-5)
    support = np.genfromtxt(path/"support.csv",names=True,delimiter=",",dtype=None,encoding="utf8")
    for key,engine,pose in (("isaac","isaac",isaac),("mujoco","mj",states)):
        n=len(pose)
        data=result[key]
        assert 1<n<=count and n==data["frames"]
        rows=support[support["engine"]==engine]
        assert len(rows)==n
        np.testing.assert_allclose(rows["t"],np.arange(n)*.02)
        if key=="isaac":
            np.testing.assert_allclose(rows["left_Fz"],forces[:,1],atol=.00051)
            np.testing.assert_allclose(rows["right_Fz"],forces[:,2],atol=.00051)
            assert (stop["time_s"] is None)==(n==count)
            if n<count:
                assert np.isclose(stop["time_s"],n*.02) and stop["terms"]
        else:
            assert (result["failure_s"] is None)==(n==count)
            if n<count:
                assert (n-1)*20<result["ticks"]<=n*20 and result["failure_terms"]
            else:
                assert result["ticks"]==(count-1)*20
        np.testing.assert_allclose(pose[0,:7],ref["root"][0,:7],atol=1e-6)
        assert np.isclose(data["completion"],(n-1)/(count-1))
        assert np.isclose(data["seconds"],(n-1)/50)
        ref_xy=ref["root"][:n,:2]
        delta=np.linalg.norm(pose[:,:2]-ref_xy,axis=1)*1000
        assert np.isclose(delta.mean(),data["mean_xy_error_mm"],atol=1e-4)
        assert np.isclose(delta.max(),data["root_tracking_max_mm"],atol=1e-4)
        audit[key] = dict(sample_fraction=n/count,
            forward_m=float(pose[-1,1]-pose[0,1]),
            reference_prefix_forward_m=float(ref_xy[-1,1]-ref_xy[0,1]),
            reference_forward_m=float(ref["root"][-1,1]-ref["root"][0,1]),
            first_lift=lift_stats(rows))
    audit["isaac_stop"]=stop
    audit["reference_sha256"]=sha(path/"kick.npz")
    return audit


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=["walk","kick"])
    print(json.dumps(verify(p.parse_args().case),indent=2,allow_nan=False))

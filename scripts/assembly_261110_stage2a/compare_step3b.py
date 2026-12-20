"""Compare original and relaxed XY tracking on the same valid time interval."""
from pathlib import Path
import json
import numpy as np
import mujoco as mj
from verify_step3b import BASE, STEP, ROOT, sha

NEW = STEP / "kick"
NAMES = (("isaac", "isaac.npy"), ("mj", "states.npy"))


def read_runs():
    assert sha(BASE/"kick.npz") == sha(NEW/"kick.npz")
    ref = np.load(NEW/"kick.npz")
    model = mj.MjModel.from_xml_path(str(ROOT/"assembly_261110_v20_phase_gate_yaw235/mujoco/robot.xml"))
    idx = [model.joint(n).qposadr[0] for n in ref["names"]]
    assert model.nq == len(idx)+7 == 37
    runs = {}
    for label, directory in (("1.0", BASE), ("0.25", NEW)):
        forces = (ROOT/"assembly_261110_stage2a_step3a" if directory==BASE else NEW)/"support.csv"
        table = np.genfromtxt(forces,delimiter=",",names=True,dtype=None,encoding="utf8")
        for name,file in NAMES:
            raw = np.load(directory/file)
            joints = raw[:,7:37] if name=="isaac" else raw[:,idx]
            values = table[table["engine"]==name]
            assert len(values)==len(raw)
            np.testing.assert_allclose(values["t"],np.arange(len(raw))*.02)
            err = np.abs(joints-ref["q"][:len(raw)])
            runs[label,name] = (raw[:,:2],err,values)
    return ref,runs


def summary(ref,runs):
    n = min(len(xy) for xy,_,_ in runs.values())
    output = {"last_common_s":(n-1)*.02, "frames":n, "runs":{}}
    for (weight,name),(xy,err,rows) in runs.items():
        # Exclude reset. Integrate measured forces over the 200 ms before
        # each run's right foot first clears 10 mm.
        indices = np.flatnonzero(rows["right_gap_mm"]>10)
        i = int(indices[0]) if len(indices) else None
        lift = None
        if i is not None:
            window = rows[max(1,i-10):i]
            total = (window["left_Fz"] + window["right_Fz"]).sum()
            ratio = float(window["left_Fz"].sum()/total) if total>1e-5 else None
            lift = dict(time_s=i*.02, pre_left_share=ratio, lat_mm=rows[i]["lat_mm"], fore_mm=rows[i]["fore_mm"])
        delta = np.linalg.norm(xy[:n]-ref["root"][:n,:2],axis=1)*1000
        foot_err = np.abs(rows["right_gap_mm"][:n]-ref["xyz"][:n,1,:,2].min(1)*1000)
        output["runs"][weight+"_"+name] = dict(
            lower_mae=float(err[:n,np.r_[0:12,28:30]].mean()),
            upper_mae=float(err[:n,12:28].mean()),
            xy_mean_mm=float(delta.mean()), xy_peak_mm=float(delta.max()),
            right_gap_mae_mm=float(foot_err.mean()), right_gap_max_error_mm=float(foot_err.max()),
            first_lift=lift)
    return output


def plot(runs):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"svg.fonttype":"none","svg.hashsalt":"2a3b","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,
                         "axes.labelcolor":"#30475d","text.color":"#152d42",
                         "xtick.color":"#40576a","ytick.color":"#40576a"})
    fig,axes=plt.subplots(3,2,figsize=(10,6.8),sharex=True,sharey="row")
    colors={"1.0":"#225ea8","0.25":"#c4501a"}
    fig.subplots_adjust(left=.11,right=.975,bottom=.14,top=.81,hspace=.22,wspace=.12)
    fig.text(.045,.945,"Low kick   /   Left-foot support during takeoff",weight="bold",size=17)
    fig.text(.046,.9,"000433 at 0.7×     •     seed 42     •     valid samples",size=10)
    fig.text(.53,.9,"XY 1.0",color=colors["1.0"],weight="bold")
    fig.text(.635,.9,"XY 0.25",color=colors["0.25"],weight="bold")
    fig.text(.755,.9,"Shaded = sole bounds",color="#2e7257")
    for col,(engine,_) in enumerate(NAMES):
        axes[0,col].set_title(("Isaac Lab","MuJoCo")[col],size=13,weight="bold")
        for j,field in enumerate(("left_share","lat_mm","fore_mm")):
            ax=axes[j,col]
            ax.tick_params(length=0,pad=5)
            ax.grid(axis="y",color="#dbe4ec",linewidth=.7)
            ax.set_xlim(.6,1.46)
            ax.set_xticks(np.arange(.6,1.41,.1))
            if j:
                bound=(16.5,37)[j-1]
                ax.axhspan(-bound,bound,color="#d9f2e7",zorder=0)
                ax.axhline(0,color="#88a6a2",lw=.7)
            else:
                ax.set_ylim(-5,105)
            for weight in colors:
                rows=runs[weight,engine][2]
                use=rows["t"]>=.6
                t=rows["t"][use]
                y=rows[field][use]*(100 if j==0 else 1)
                ax.plot(t,y,color=colors[weight],lw=2,marker="o" if np.isfinite(y).sum()<3 else None)
                lift=np.flatnonzero(rows["right_gap_mm"]>10)
                if len(lift):
                    ax.axvline(rows["t"][lift[0]],ls=":",lw=1,color=colors[weight])
            if col==0:
                ax.set_ylabel(("Left load (%)","CoM right (mm)","CoM forward (mm)")[j])
        axes[2,col].set_xlabel("Time (s)")
    fig.text(.045,.025,"Dotted lines mark first right clearance >10 mm. Baseline Isaac load was only logged every 0.48 s.",size=9)
    fig.savefig(NEW/"transfer.svg",metadata={"Date":None})
    plt.close(fig)


if __name__=="__main__":
    reference, runs=read_runs()
    report=summary(reference,runs)
    (NEW/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plot(runs)

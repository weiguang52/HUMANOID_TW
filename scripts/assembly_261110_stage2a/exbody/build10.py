"""Generate independent Step 9 replicas with only the separation threshold changed."""
import sys
from pathlib import Path
here=Path(__file__).parent
tag=sys.argv[1]
assert tag in ("a","b")
margin=sys.argv[2] if len(sys.argv)>2 else "0.046"
assert margin in ("0.046","0.045")
variant="margin10"+tag
stage="step10"+tag
template=(here/"build.py").read_text()
if tag=="b":
    template=template.replace("step7","physical10").replace("001828_0.45","008293_0.45").replace("539","488")
    template=template.replace("354782d01e5dea99e9bddaa0a6381ffe1fca7b49d9ff707dcd18f2cb1186e172","0ceb49017433be35a1c7ff34b112cf2821aff23acd17dbe2b13e473615b11a37")
builder=(here/"build9.py").read_text().replace('(here/"build.py").read_text()','template').replace("warm9",variant).replace("step9",stage)
exec(compile(builder,"build9.py","exec"))
patch("mimic.py","    r.upper_deviation=None",f"""    if not play:
        assert r.feet_too_near.weight==-50 and r.feet_too_near.params["min_dist"]==.042
        r.feet_too_near.params["min_dist"]={margin}
    r.upper_deviation=None""")
patch("run.py","    cfg.seed = 42",'''    assert cfg.episode_length_s > LAST*.02
    cfg.seed = 42''')
patch("run.py","        sep = frozen.feet_too_near(base,.042)",f"""        threshold=cfg.rewards.feet_too_near.params["min_dist"]
        assert threshold=={margin}
        sep = frozen.feet_too_near(base,threshold)""")
patch("run.py","            penalty = frozen.feet_too_near(base,.042)",'''            info=frozen.audit(base)
            print("NOMINAL_DISTANCE",info["min_m"],threshold,flush=True)
            assert info["min_m"]>threshold
            penalty = frozen.feet_too_near(base,threshold)''')
patch("run.py","        assert not sep.any()\n        weights=", "        weights=")
# Probe actual nominal posture before enforcing the all-frame upper-only RSI check.
patch("run.py","            assert not penalty.any()","            assert not penalty.any() and not sep.any()")
for name in ("curve","lifts"):
    x=(here/(name+".py")).read_text().replace("warm9",variant)
    if tag=="b":
        x=x.replace("539","488")
    (dest/(name+".py")).write_text(x)
shutil.copyfile(out.parents[1]/"assembly_261110_stage2a_step9/heading.py",out.parent/"heading.py")
heading=out.parent/"heading.py"
heading.write_text(heading.read_text().replace("yaw(ref)-offset","yaw(ref[:len(x)])-offset").replace("ref[:,:2]","ref[:len(x),:2]"))

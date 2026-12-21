"""Generate a separate execution tree for issue 24, using pinned code and reference."""
from pathlib import Path
import subprocess,hashlib,difflib,sys
sep100 = "--sep100" in sys.argv
sep36 = "--sep36" in sys.argv
budget = "--budget6k" in sys.argv
assert sum((sep36,sep100,budget)) <= 1
BASE="f2977db12f751dc84acdeb4d497f03435f3f2ce0"
SRC=Path("scripts/assembly_261110_stage2a")
RUN=Path("scripts/assembly_261110_sep100" if sep100 else "scripts/assembly_261110_rot4")
OUT=Path("validation_artifacts")/("assembly_261110_stage2a_step4c" if sep100 else "assembly_261110_stage2a_step4b")
if sep36:
    RUN=SRC.with_name("assembly_261110_sep36")
    OUT=OUT.with_name("assembly_261110_stage2a_step4d")
if budget:
    RUN=SRC.with_name("assembly_261110_budget6k")
    OUT=OUT.with_name("assembly_261110_stage2a_step5")
source=OUT.with_name("assembly_261110_stage2a_step3b")/"walk/kick.npz"
expected="fd69ae704063ac61c8e00215c9bdc3bf32fc3b5091102e38feaad2a2353c4efe"
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
assert not (OUT/"walk/model_0.pt").exists()
subprocess.run(["git","diff","--quiet",BASE,"--","assets/assembly_261110_mass_v2","source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110","scripts/assembly_261110_stage1"],check=True)
RUN.mkdir(exist_ok=True)
(OUT/"walk").mkdir(exist_ok=True,parents=True)
(OUT/"walk/kick.npz").write_bytes(source.read_bytes())
diff=[]
for file in ("mimic.py","run.py","playback.py","replay.py","align.py","derive.py","support.py","kick_metrics.py","verify_step3b.py","walk_train.sh","walk_probe.sh","metrics3b.sh"):
    raw=subprocess.check_output(["git","show",f"{BASE}:{SRC/file}"]).decode()
    text=raw.replace("assembly_261110_stage2a_step3b",OUT.name).replace(str(SRC),str(RUN))
    if file=="walk_probe.sh":
        text=text.replace('bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/walk_input.py"',f'echo "{expected}  $O/kick.npz" | sha256sum -c -')
    if sep36 and file=="run.py":
        assert text.count("frozen.feet_too_near(base,.042)")==2
        text=text.replace("frozen.feet_too_near(base,.042)", "frozen.feet_too_near(base,.036)")
        text=text.replace('            print("SEPARATION",','            assert len(sep)==347 and not sep.any()\n            print("SEPARATION",')
        assert "assert len(sep)==347" in text
    if sep36 and file=="verify_step3b.py":
        text=text.replace("SEPARATION 33 ","SEPARATION 0 ")
    if budget and file=="walk_train.sh":
        assert text.count("TRAIN_OK 2499")==1
        text=text.replace("TRAIN_OK 2499","TRAIN_OK 5999")
    if budget and file=="verify_step3b.py":
        assert text.count("(2500,347)")==1
        text=text.replace("(2500,347)","(6000,347)")
    if budget and file=="mimic.py":
        assert '+2*torch.exp(-angle/.012)' in text
        assert 'weight=-50.,params={"min_dist":.042}' in text
    if budget and file=="run.py":
        old="num_learning_iterations=2500"
        new="num_learning_iterations=6000"
        assert text.count(old)==1 and "cfg.seed = 42" in text and '"train":4096' in text
        updated=text.replace(old,new)
        diff=list(difflib.unified_diff(text.splitlines(),updated.splitlines(),fromfile="baseline",tofile="budget6k",lineterm=""))
        assert updated.replace(new,old)==text
        text=updated
    if not budget and file=="mimic.py":
        old="+2*torch.exp(-angle/.012)"
        new="+4*torch.exp(-angle/.012)"
        if sep100 or sep36:
            assert text.count(old)==1
            old=next(line for line in text.splitlines() if "feet_too_near=RewardTermCfg" in line)
            assert 'weight=-50.' in old and '"min_dist":.042' in old
            new=old.replace('"min_dist":.042','"min_dist":.036') if sep36 else old.replace('weight=-50.', 'weight=-100.')
        assert text.count(old)==1
        updated=text.replace(old,new)
        diff=list(difflib.unified_diff(text.splitlines(),updated.splitlines(),fromfile="baseline",tofile="sep36" if sep36 else "sep100" if sep100 else "rot4",lineterm=""))
        assert updated.replace(new,old)==text
        changes=[line for line in diff[2:] if line.startswith(("+","-"))]
        assert len(changes)==2 and changes[0][1:].strip()==old.strip() and changes[1][1:].strip()==new.strip()
        text=updated
    (RUN/file).write_text(text)
assert diff
print("\n".join(diff))
print("Reference SHA256",expected)

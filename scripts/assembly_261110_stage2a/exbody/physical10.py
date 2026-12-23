"""Re-run pinned CPU pipeline for the second clip in an isolated tree."""
from pathlib import Path
code=Path("scripts/assembly_261110_stage2a/build_slow7.py").read_text()
code=code.split("assert n<1000")[0].replace("001828","008293").replace("slow7","physical10").replace("step7","physical10").replace("(.7,.45)", "(.45,)")
exec(compile(code,"physical10","exec"))
assert n<1000 and result["speed"]<6.5
(dest/"walk_input.py").write_text(read("walk_input.py").replace("001828_0.7","008293_0.45").replace("347",str(n)))
exec((dest/"walk_input.py").read_text())

"""Recover only the approved Step 5 checkpoint, keeping raw audit logs."""
from pathlib import Path
import hashlib, json, sys

root = Path("validation_artifacts/assembly_261110_stage2a_step5/walk")
src = Path("scripts/assembly_261110_budget6k")
ck = root/"model_4000.pt"
assert hashlib.sha256(ck.read_bytes()).hexdigest()=="c86dc17493f62084bfb8d82a54eb2fdc524524ee97c55501e2d09c154df38ea5"
old = root/"interrupted5842"
if sys.argv[1]=="prepare":
    assert not (root/"model_final.pt").exists()
    code=(src/"run.py").read_text()
    line='            runner.learn(num_learning_iterations=6000 if CASE=="walk1828" else 2000,init_at_random_ep_len=False)'
    assert code.count(line)==1
    code=code.replace(line,'''            assert CASE=="walk1828"
            runner.load(str(OUT/"model_4000.pt"),map_location=args.device)
            assert runner.current_learning_iteration==4000
            opt=runner.alg.optimizer
            assert {int(v["step"]) for v in opt.state.values()}=={80020}
            runner.alg.learning_rate=opt.param_groups[0]["lr"]
            assert runner.alg.learning_rate==1e-5
            runner.current_learning_iteration+=1
            print("RECOVERED",runner.current_learning_iteration,runner.alg.learning_rate,flush=True)
            runner.learn(num_learning_iterations=1999,init_at_random_ep_len=False)
            assert {int(v["step"]) for v in opt.state.values()}=={120000}''')
    (src/"resume.py").write_text(code.replace('args.mode+".jsonl"','"resume.jsonl"'))
    log=(root/"train.log").read_bytes()
    cut=log.index(b"Learning iteration 4001/6000")
    assert len((root/"train.jsonl").read_bytes().splitlines())==5842
    old.mkdir()
    for name in ("train.log","train.jsonl"):
        (root/name).rename(old/name)
    (root/"train.log").write_bytes(log[:log.rfind(b"\n",0,cut)+1])
elif sys.argv[1]=="merge":
    rows=(old/"train.jsonl").read_text().splitlines()[:4001]
    for i,line in enumerate((root/"resume.jsonl").read_text().splitlines(),1):
        row=json.loads(line)
        for key,stride in (("control_step",24),("physics_tick",480)):
            assert row[key]==i*stride
            row[key]+=4001*stride
        rows.append(json.dumps(row))
    assert len(rows)==6000
    (root/"train.jsonl").write_text("\n".join(rows)+"\n")

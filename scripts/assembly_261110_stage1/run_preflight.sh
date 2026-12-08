#!/usr/bin/env bash
set -uo pipefail
REPO=/root/gpufree-data/projects/HUMANOID_TW
OUT=/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/smoke4096_seed42_v1
test ! -e "$OUT" || { echo "Refusing existing output $OUT"; exit 2; }
mkdir -p "$OUT"
cd "$REPO"
scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/train.py --headless --num-envs 4096 --updates 10 --seed 42 --out "$OUT" > "$OUT/worker.log" 2>&1
code=$?
echo "$code" > "$OUT/process.exit"
/root/gpufree-data/conda_envs/env_supermimic/bin/python - "$OUT" <<'PY'
import pathlib,json,sys
p=pathlib.Path(sys.argv[1])
try:
 r=json.loads((p/'result.json').read_text())
 ok=r['status']=='completed' and r['requested_envs']==4096 and r['ppo_updates_completed']==10 and r['finite']
except Exception as e:r={'error':type(e).__name__+': '+str(e)};ok=False
(p/'worker_status.json').write_text(json.dumps({'passed_preflight':ok,'result':r},indent=2)+'\n')
print('SMOKE4096_PASS',ok,flush=True)
raise SystemExit(0 if ok else 1)
PY

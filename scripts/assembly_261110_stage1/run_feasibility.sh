#!/usr/bin/env bash
set -uo pipefail
REPO=/root/gpufree-data/projects/HUMANOID_TW
OUT=/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/feasibility_seed42_v1
test ! -e "$OUT" || exit 2
mkdir -p "$OUT"
cd "$REPO"
git rev-parse HEAD > "$OUT/source_commit.txt"
df -h /root/gpufree-data > "$OUT/disk_before.txt"
echo training > "$OUT/status"
scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/train.py \
 --headless --num-envs 4096 --updates 1000 --seed 42 --out "$OUT" \
 > "$OUT/worker.log" 2>&1
code=$?
echo "$code" > "$OUT/process.exit"
/root/gpufree-data/conda_envs/env_supermimic/bin/python - "$OUT" <<'PY'
import pathlib,json,sys
p=pathlib.Path(sys.argv[1])
try:
 r=json.loads((p/'result.json').read_text())
 ok=r['status']=='completed' and r['ppo_updates_completed']==1000 and r['finite']
except Exception as e:r={'error':str(e)};ok=False
(p/'worker_status.json').write_text(json.dumps({'passed':ok,'result':r},indent=2)+'\n')
(p/'status').write_text('trained_pending_evaluation\n' if ok else 'failed\n')
PY

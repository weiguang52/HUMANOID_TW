#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/projects/HUMANOID_TW
STATE=/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23
OUT="$STATE/yaw_sharp_v6_seed42_v1"
EVAL="$STATE/yaw_sharp_v6_seed42_v1_evaluation"
PY=/root/gpufree-data/conda_envs/env_supermimic/bin/python
test -f "$OUT/model_2300.pt"
test ! -e "$EVAL"
mkdir -p "$OUT"
trap 'echo failed > "$OUT/status"' ERR
git rev-parse HEAD > "$OUT/source_commit.txt"
echo training > "$OUT/status"
scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/train.py \
 --headless --num-envs 4096 --updates 2500 --seed 42 --variant yaw_sharp_v6 --resume "$OUT/model_2300.pt" --out "$OUT" > "$OUT/resume_worker.log" 2>&1
"$PY" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
a=json.loads((Path(sys.argv[1])/'result.json').read_text())
assert a['status']=='completed' and a['finite'] and a['ppo_updates_completed']==2500,a
assert a['xy_reward_formula_verified'] and a['servo_caps_verified']
PY
echo trained_pending_evaluation > "$OUT/status"
"$PY" scripts/assembly_261110_stage1/audit_checkpoint.py --checkpoint "$OUT/model_final.pt" --out "$OUT/checkpoint_audit.json"
echo evaluating > "$OUT/status"
scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/evaluate.py \
 --headless --checkpoint "$OUT/model_final.pt" --out "$EVAL" --asset mass_v2 --variant yaw_sharp_v6 --seconds 20 --repetitions 8 > "$STATE/yaw_sharp_v6_evaluation.log" 2>&1
"$PY" - "$EVAL" <<'PY'
import json,sys
from pathlib import Path
a=json.loads((Path(sys.argv[1])/'result.json').read_text())
assert a['status']=='completed' and a['finite'] and len(a['summaries'])==9 and len(a['trials'])==72,a
assert all(t['physics_motor_ticks']>0 for t in a['trials'])
PY
for baseline in axis_decomposed_v5 lateral_v4; do
 "$PY" scripts/assembly_261110_stage1/compare_trials.py \
  --baseline "$STATE/${baseline}_seed42_v1_evaluation" --candidate "$EVAL" --out "$OUT/compare_${baseline}.json"
done
echo diagnostics_complete_pending_review > "$OUT/status"

#!/usr/bin/env bash
set -uo pipefail
cd /root/gpufree-data/projects/HUMANOID_TW
STATE=/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23
TRAIN="$STATE/feasibility_seed42_v1"
OUT="$STATE/feasibility_seed42_v1_evaluation"
PY=/root/gpufree-data/conda_envs/env_supermimic/bin/python
test ! -e "$OUT" || exit 2
echo waiting_training > "$STATE/evaluation_queue_status"
while true; do
 status=$(cat "$TRAIN/status" 2>/dev/null || true)
 if [ "$status" = failed ]; then
  echo blocked_training_failed > "$STATE/evaluation_queue_status"
  exit 1
 fi
 if [ "$status" = trained_pending_evaluation ]; then break; fi
 sleep 20
done
test "$(cat "$TRAIN/process.exit")" = 0 || exit 1
test -f "$TRAIN/model_final.pt" || exit 1
echo evaluating > "$STATE/evaluation_queue_status"
scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/evaluate.py \
 --headless --checkpoint "$TRAIN/model_final.pt" --out "$OUT" \
 --seconds 20 --repetitions 8 > "$STATE/feasibility_seed42_v1_evaluation.log" 2>&1
code=$?
"$PY" - "$OUT" "$code" "$STATE" <<'PY'
import pathlib,json,sys
p=pathlib.Path(sys.argv[1]);state=pathlib.Path(sys.argv[3])
try:
 r=json.loads((p/'result.json').read_text())
 ok=int(sys.argv[2])==0 and r['status']=='completed' and r['finite']
except Exception as e:r={'error':str(e)};ok=False
status='diagnostics_complete_pending_review' if ok else 'evaluation_failed'
(state/'evaluation_queue_status').write_text(status+'\n')
(state/'feasibility_seed42_v1'/'status').write_text(status+'\n')
print(status,flush=True)
PY

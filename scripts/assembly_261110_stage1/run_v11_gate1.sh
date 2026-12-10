#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/projects/HUMANOID_TW
S=/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23
G="$S/v11_gate1_five_seeds"
PY=/root/gpufree-data/conda_envs/env_supermimic/bin/python
mkdir -p "$G"
trap 'echo failed > "$G/status"' ERR
for seed in 42 0 123 2024 7; do
 T="$S/yaw_weight_v11_seed${seed}_v1"
 if [ "$seed" != 42 ]; then
  test ! -e "$T"
  mkdir -p "$T"
  echo "training_seed$seed" > "$G/status"
  scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/train.py --headless --num-envs 4096 --updates 2500 --seed "$seed" --variant yaw_weight_v11 --out "$T" > "$T/worker.log" 2>&1
 fi
 "$PY" - "$T" <<'PY'
import sys,json
from pathlib import Path
a=json.loads((Path(sys.argv[1])/'result.json').read_text())
assert a['status']=='completed' and a['ppo_updates_completed']==2500 and a['finite']
PY
 "$PY" scripts/assembly_261110_stage1/audit_checkpoint.py --checkpoint "$T/model_final.pt" --out "$G/checkpoint_seed$seed.json"
 echo "evaluating_seed$seed" > "$G/status"
 scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/evaluate.py --headless --checkpoint "$T/model_final.pt" --out "$G/seed$seed" --seed "$seed" --random-phases --asset mass_v2 --variant yaw_weight_v11 --seconds 20 --repetitions 16 > "$G/evaluate_seed$seed.log" 2>&1
 "$PY" - "$G/seed$seed" <<'PY'
import sys,json
from pathlib import Path
a=json.loads((Path(sys.argv[1])/'result.json').read_text())
assert a['status']=='completed' and a['finite'] and len(a['trials'])==144
PY
done
echo gate1a_data_complete_pending_full_audit > "$G/status"

#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=0
export TW_CLIP=000433
O=validation_artifacts/assembly_261110_stage2a_step2
A=scripts/assembly_261110_stage2a
S=scripts/assembly_261110_stage1
test ! -e "$O/model_0.pt"
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/derive.py" >"$O/derive.log"
bash "$S/python.sh" "$A/run.py" --mode probe --headless >"$O/check.log" 2>&1
grep -q 'PROBE_OK 147' "$O/check.log"
git diff --quiet c213849 -- assets/assembly_261110_mass_v2 source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110 "$S"
bash "$S/python.sh" "$A/run.py" --headless --mode train >"$O/train.log" 2>&1
grep -q 'TRAIN_OK 1999' "$O/train.log"
bash "$S/python.sh" "$A/run.py" --headless --mode play >"$O/play.log" 2>&1
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/replay.py" >"$O/replay.log" 2>&1
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/kick_metrics.py"

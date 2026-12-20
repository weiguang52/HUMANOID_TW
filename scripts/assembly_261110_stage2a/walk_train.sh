#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES=0 TW_CLIP=walk1828
A=scripts/assembly_261110_stage2a
O=validation_artifacts/assembly_261110_stage2a_step3b/walk
S=scripts/assembly_261110_stage1
test ! -e "$O/model_0.pt"
bash "$A/walk_probe.sh"
grep -q 'NOMINAL_OK' "$O/probe.log"
grep -q 'PROBE_OK 347' "$O/probe.log"
echo 0 >"$O/probe.exit"
git diff --quiet c213849 -- assets/assembly_261110_mass_v2 source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110 "$S"
bash "$S/python.sh" "$A/run.py" --mode train --headless >"$O/train.log" 2>&1
grep -q 'TRAIN_OK 2499' "$O/train.log"
bash "$S/python.sh" "$A/run.py" --mode play --headless >"$O/play.log" 2>&1
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/replay.py" >"$O/replay.log" 2>&1
bash "$A/metrics3b.sh" walk1828 >"$O/analysis.log" 2>&1

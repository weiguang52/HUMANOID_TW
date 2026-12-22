#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES=0 TW_CLIP=walk1828
A=scripts/assembly_261110_budget6k
O=validation_artifacts/assembly_261110_stage2a_step5/walk
S=scripts/assembly_261110_stage1
P=scripts/assembly_261110_stage2a/resume_budget6k.py
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$P" prepare
bash "$S/python.sh" "$A/resume.py" --mode train --headless >>"$O/train.log" 2>&1
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$P" merge
grep -q 'TRAIN_OK 5999' "$O/train.log"
bash "$S/python.sh" "$A/run.py" --mode play --headless >"$O/play.log" 2>&1
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/replay.py" >"$O/replay.log" 2>&1
bash "$A/metrics3b.sh" walk1828 >"$O/analysis.log" 2>&1

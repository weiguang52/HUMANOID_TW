#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=''
O=validation_artifacts/assembly_261110_stage2a_step5
P=scripts/assembly_261110_mass_v2/python_cpu.sh
test "$(cat "$O/walk/exit")" = 0
bash "$P" scripts/assembly_261110_budget6k/verify_step3b.py walk >"$O/walk/verified.json"
bash "$P" scripts/assembly_261110_stage2a/audit_walk.py --budget6k >"$O/results.log"
bash "$P" scripts/assembly_261110_stage2a/budget_curve.py "$O/walk/train.log" >"$O/milestones.json"

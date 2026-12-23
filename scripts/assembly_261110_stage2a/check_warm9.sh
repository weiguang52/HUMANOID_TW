#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=''
O=validation_artifacts/assembly_261110_stage2a_step9
P=scripts/assembly_261110_mass_v2/python_cpu.sh
test "$(cat "$O/walk/exit")" = 0
bash "$P" scripts/assembly_261110_warm9/verify_step3b.py walk >"$O/walk/verified.json"
bash "$P" scripts/assembly_261110_stage2a/audit_walk.py --warm9 >"$O/results.log"
bash "$P" scripts/assembly_261110_stage2a/exbody/curve.py "$O/walk/train.log" --ex8 >"$O/milestones.json"
bash "$P" scripts/assembly_261110_stage2a/exbody/lifts.py "$O/walk" >"$O/lifts.json"

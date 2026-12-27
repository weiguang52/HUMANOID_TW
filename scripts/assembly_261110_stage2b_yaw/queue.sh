#!/bin/bash
set -eu
T=scripts/assembly_261110_stage2b_yaw
H=validation_artifacts/assembly_261110_stage2b_step4b
while tmux has-session -t =yaw25 2>/dev/null; do sleep 30; done
test "$(cat "$H/exit")" = 0
test "$(cat "$H/status")" = evaluated
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$T/diagnose.py"
(cd "$H" && python "../../$T/report.py" >REPORT.tmp && mv REPORT.tmp REPORT.md)

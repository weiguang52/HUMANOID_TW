#!/bin/bash
set -eu
T=scripts/assembly_261110_stage2b_mix
H=validation_artifacts/assembly_261110_stage2b_step2
while tmux has-session -t =mix25 2>/dev/null; do sleep 30; done
test "$(cat "$H/exit")" = 0
test "$(cat "$H/status")" = evaluated
(cd "$H" && python "../../$T/report.py" >REPORT.tmp && mv REPORT.tmp REPORT.md)

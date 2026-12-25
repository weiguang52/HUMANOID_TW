#!/bin/bash
set -eu
T=scripts/assembly_261110_stage2b_sole
H=validation_artifacts/assembly_261110_stage2b_step3
while tmux has-session -t =sole25 2>/dev/null; do sleep 30; done
test "$(cat "$H/exit")" = 0
test "$(cat "$H/status")" = evaluated
(cd "$H" && python "../../$T/report.py" >REPORT.tmp && mv REPORT.tmp REPORT.md)

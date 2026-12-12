#!/usr/bin/env bash
set -eu
S=/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23
while tmux has-session -t '=issue23_v14' 2>/dev/null; do sleep 30; done
test "$(cat "$S/v14_queue_status")" = dual_engine_complete_pending_visual_review_and_report
bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage1/v14_metrics.py
echo comparison_complete

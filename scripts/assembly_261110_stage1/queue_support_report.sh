#!/bin/bash
set -euo pipefail
cd /root/gpufree-data/projects/HUMANOID_TW
P=/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23
while true; do
 status=$(cat "$P/support_load_v2_seed42_v1/status" 2>/dev/null || true)
 case "$status" in
 diagnostics_complete_pending_review) break;;
 failed|evaluation_failed) exit 1;;
 esac
 sleep 20
done
PY=/root/gpufree-data/conda_envs/env_supermimic/bin/python
"$PY" scripts/assembly_261110_stage1/compare_trials.py \
 --baseline "$P/feasibility_seed42_v1_evaluation" \
 --candidate "$P/support_load_v2_seed42_v1_evaluation" \
 --out "$P/support_load_v2_comparison.json"
"$PY" scripts/assembly_261110_stage1/render_recorded.py \
 --evaluation "$P/support_load_v2_seed42_v1_evaluation" --case forward020

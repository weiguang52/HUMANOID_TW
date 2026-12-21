#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
A=scripts/assembly_261110_stage2a
O=validation_artifacts/assembly_261110_stage2a_step5
while tmux has-session -t =budget6k 2>/dev/null; do
    if test -s "$O/walk/train.log"; then
        if bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/budget_curve.py" "$O/walk/train.log" --partial >"$O/live.tmp"; then
            mv "$O/live.tmp" "$O/live.json"
        fi
    fi
    sleep 60
done
bash "$A/check_budget6k.sh"

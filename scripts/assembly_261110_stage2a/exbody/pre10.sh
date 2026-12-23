#!/bin/bash
set -eu
A=scripts/assembly_261110_stage2a
P=scripts/assembly_261110_mass_v2/python_cpu.sh
for clip in a b; do
    R=scripts/assembly_261110_margin10$clip
    O=validation_artifacts/assembly_261110_stage2a_step10$clip
    W=$O/walk
    if ! bash "$R/walk_probe.sh"; then
        awk '/^NOMINAL_DISTANCE / && $2<=0.046 && $2>0.045 {ok=1} END {exit !ok}' "$W/probe.log"
        cp "$W/probe.log" "$O/nominal46.log"
        bash "$P" "$A/exbody/build10.py" "$clip" 0.045
        bash "$R/walk_probe.sh"
    fi
    grep -E 'NOMINAL_DISTANCE|NOMINAL_OK|PROBE_OK' "$W/probe.log"
    grep TRANSFER "$W/align.log"
    cat "$W/errors.log"
    echo 0 >"$W/probe.exit"
done

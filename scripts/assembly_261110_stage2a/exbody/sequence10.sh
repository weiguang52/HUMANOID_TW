#!/bin/bash
set -eu
A=scripts/assembly_261110_stage2a
P=scripts/assembly_261110_mass_v2/python_cpu.sh
D=validation_artifacts/assembly_261110_stage2a_step10
test "$(cat "$D/pre.exit")" = 0
for clip in a b; do
    R=scripts/assembly_261110_margin10$clip
    O=$D$clip
    W=$O/walk
    test "$(cat "$W/probe.exit")" = 0
    test ! -e "$W/train.log"
    grep -q 'TRANSFER critic' "$W/align.log"
    echo "$clip training" >"$D/status"
    sed '/^bash .*walk_probe.sh/d' "$R/walk_train.sh" >"$R/checked_train.sh"
    bash "$R/checked_train.sh" >"$O/worker.log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if test -s "$W/train.log"; then
            bash "$P" "$R/curve.py" "$W/train.log" --ex8 --partial >"$O/live.json" || true
        fi
        sleep 30
    done
    code=0
    wait "$pid" || code=$?
    echo "$code" >"$W/exit"
    test "$code" = 0
    echo "$clip verification" >"$D/status"
    bash "$P" "$R/verify_step3b.py" walk >"$W/verified.json"
    bash "$P" "$A/audit_walk.py" --margin10"$clip" >"$O/results.log"
    bash "$P" "$R/curve.py" "$W/train.log" --ex8 >"$O/milestones.json"
    bash "$P" "$R/lifts.py" "$W" >"$O/lifts.json"
    bash "$P" "$O/heading.py" >"$O/heading.json"
    echo 0 >"$O/check.exit"
done
echo verified >"$D/status"

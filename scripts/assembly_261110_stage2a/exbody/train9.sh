#!/bin/bash
set -eu
R=scripts/assembly_261110_warm9
O=validation_artifacts/assembly_261110_stage2a_step9
W=$O/walk
test "$(cat "$W/probe.exit")" = 0
test ! -e "$W/train.log"
test -s "$O/zero_lifts.json"
grep -q 'TRANSFER critic' "$W/align.log"
mkdir "$O/zero"
cp "$W"/{isaac.npy,states.npy,policy.pt,metrics.json,isaac_stop.json,isaac_fz.csv,contract.json,errors.log} "$O/zero/"
sed '/^bash .*walk_probe.sh/d' "$R/walk_train.sh" | bash -e

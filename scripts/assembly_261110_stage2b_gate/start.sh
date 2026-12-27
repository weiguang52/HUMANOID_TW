#!/bin/bash
set -euo pipefail
rev=1d9db52268987f798d619e6460ce0fa29e828851
T=scripts/assembly_261110_stage2b_yaw
G=validation_artifacts/assembly_261110_stage2b_formal_gate
mkdir -p "$G"
test -d "$G/assembly_261110_stage1" || ln -s ../../scripts/assembly_261110_stage1 "$G/assembly_261110_stage1"
exec 9>"$G/run.lock"
flock -n 9
trap 'echo $? >"$G/exit"' EXIT
for seed in 0 123; do
    D=validation_artifacts/assembly_261110_stage2b_gate_seed$seed
    S=$G/code$seed
    test ! -e "$D/train"
    mkdir -p "$S"
    git diff --exit-code "$rev" -- source scripts/assembly_261110_stage1 scripts/assembly_261110_mass_v2 "$T"
    for f in $(git ls-tree -r --name-only "$rev" "$T"); do
        git show "$rev:$f" | sed "s/cfg.seed = 42$/cfg.seed = $seed/;s/stage2b_step4b/stage2b_gate_seed$seed/g;s@$T@$S@g" >"$S/${f##*/}"
    done
    grep -q "cfg.seed = $seed$" "$S/run.py"
    bash "$S/prepare.sh"
    echo "$seed preflight" >"$G/status"
    bash "$S/preflight.sh" >"$D/pre.log" 2>&1
    grep -q 'SOLE_OK 4218' "$D/train/probe.log"
    test "$(grep -c np.float32 "$D/pre.log")" = 11
    echo 0 >"$D/pre.exit"
    echo "$seed training and evaluation" >"$G/status"
    bash "$S/execute.sh" >"$D/worker.log" 2>&1
    echo 0 >"$D/exit"
done
echo reporting >"$G/status"
python scripts/assembly_261110_stage2b_gate/report.py >"$G/REPORT.tmp"
mv "$G/REPORT.tmp" "$G/REPORT.md"
echo reviewed_pending >"$G/status"

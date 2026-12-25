#!/bin/bash
set -eu
export TW_CLIP=walk1828
unset EVAL_CLIP
T=scripts/assembly_261110_stage2b_sole
H=validation_artifacts/assembly_261110_stage2b_step3
S=scripts/assembly_261110_stage1/python.sh
P=scripts/assembly_261110_mass_v2/python_cpu.sh
mkdir -p "$H/train"
test ! -e "$H/train/train.log"
sha256sum -c "$H/split.sha256"
CUDA_VISIBLE_DEVICES=0 bash "$S" "$T/run.py" --mode probe --headless >"$H/train/probe.log" 2>&1
grep -E 'CLIP_ENDS|NOMINAL_OK|PROBE_OK|WEIGHTS' "$H/train/probe.log"
grep -q NOMINAL_OK "$H/train/probe.log"
grep -q MIX_OK "$H/train/probe.log"
for k in $(cat "$H/ids"); do
    export EVAL_CLIP=$k
    echo "$k" >"$H/checking"
    CUDA_VISIBLE_DEVICES=0 bash "$S" "$T/run.py" --mode align --headless >"$H/$k/align.log" 2>&1
    CUDA_VISIBLE_DEVICES='' bash "$P" "$T/align.py" >"$H/$k/errors.log" 2>&1
    echo "$k $(cat "$H/$k/errors.log")"
done
echo 0 >"$H/train/probe.exit"

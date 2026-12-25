#!/bin/bash
set -eu
T=scripts/assembly_261110_stage2b_mix
H=validation_artifacts/assembly_261110_stage2b_step2
P=scripts/assembly_261110_mass_v2/python_cpu.sh
S=scripts/assembly_261110_stage1/python.sh
export TW_CLIP=walk1828 CUDA_VISIBLE_DEVICES=''
unset EVAL_CLIP
while tmux has-session -t =mixpre25 2>/dev/null; do sleep 10; done
test "$(cat "$H/pre.exit")" = 0
sha256sum -c "$H/split.sha256"
test ! -e "$H/train/resume.log"
cd "$H/train"
cp -n train.log interrupted.log
cp -n train.jsonl interrupted.jsonl
cd - >/dev/null
echo resuming >"$H/status"
CUDA_VISIBLE_DEVICES=0 bash "$S" "$T/resume2000.py" --mode train --headless >"$H/train/resume.log" 2>&1
cd "$H/train"
grep -q 'TRAIN_OK 7999' resume.log
test "$(wc -l <resume.jsonl)" = 5999
(head -2001 interrupted.jsonl; cat resume.jsonl) >train.jsonl
(sed '/Learning iteration 2001\//,$d' interrupted.log; cat resume.log) >train.log
cd - >/dev/null
grep -q 'TRAIN_OK 7999' "$H/train/train.log"
test "$(wc -l <"$H/train/train.jsonl")" = 8000
bash "$P" "$T/curve.py" "$H/train/train.log" >"$H/milestones.json"
for k in $(cat "$H/ids"); do
    export EVAL_CLIP=$k
    echo "evaluation $k" >"$H/status"
    W=$H/$k
    ln -s ../train/model_final.pt "$W/model_final.pt"
    mv "$W/policy.pt" "$W/zero_policy.pt"
    if test -f "$H/train/policy.pt"; then ln -s ../train/policy.pt "$W/policy.pt"; fi
    CUDA_VISIBLE_DEVICES=0 bash "$S" "$T/run.py" --mode play --headless >"$W/play.log" 2>&1
    if ! test -f "$H/train/policy.pt"; then ln "$W/policy.pt" "$H/train/policy.pt"; fi
    for f in replay kick_metrics support audit; do
        bash "$P" "$T/$f.py" >"$W/$f.log" 2>&1
    done
    bash "$P" "$T/lifts.py" "$W" >"$W/lifts.json"
    bash "$P" "$T/compare.py" "$W" >"$W/heading.json"
    echo 0 >"$W/exit"
done
echo evaluated >"$H/status"

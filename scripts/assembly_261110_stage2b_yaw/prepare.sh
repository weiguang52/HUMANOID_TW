#!/bin/bash
set -eu
B=validation_artifacts/assembly_261110_stage2b_step1
D=validation_artifacts/assembly_261110_stage2b_step4b
mkdir -p "$D"
test ! -e "$D/train"
echo "48fd31de19f5a68f7bcb9f4828460be2d66922860739f769bc32bed2ca7c56e8  $D/split.json" >"$D/split.sha256"
cp "$B/split.json" "$D/"
sha256sum -c "$D/split.sha256"
python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(*(d["train"]+d["test"]))' "$D/split.json" >"$D/ids"
for k in $(cat "$D/ids"); do
    mkdir "$D/$k"
    ln -s "../../assembly_261110_stage2b_step1/$k/kick.npz" "$D/$k/kick.npz"
done
ln -s ../assembly_261110_stage2b_step1/original "$D/original"

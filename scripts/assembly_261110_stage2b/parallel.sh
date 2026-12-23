set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H=validation_artifacts/assembly_261110_stage2b_step1
P=scripts/assembly_261110_mass_v2/python_cpu.sh
awk '/^STREAM .*action_failed=0/{print $2}' "$H/cpp.log" >"$H/done"
awk 'NR==FNR{done[$1]=1;next}{n=split($0,a,"/");if(!done[substr(a[n],1,6)])print}' "$H/done" "$H/newlist" >"$H/pending"
split -n r/11 "$H/pending" "$H/part_"
for f in "$H"/part_??; do
 bash "$P" ../tw_retargeting_stage0_14a9a993/IKRetargeting_V3/tools/run_selected.py --binary ../stage0_dependencies/build_native38/tw_retarget --list "$f" --out "$H/raw" >"$f.log" 2>&1 &
done
wait
bash "$P" scripts/assembly_261110_stage2b/extended.py >"$H/extra.jsonl" 2>"$H/extra.err"

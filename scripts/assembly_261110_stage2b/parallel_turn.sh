set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H=validation_artifacts/assembly_261110_stage2b_step1
P=scripts/assembly_261110_mass_v2/python_cpu.sh
split -n r/11 "$H/turnlist" "$H/turnpart_"
for f in "$H"/turnpart_??; do
 bash "$P" ../tw_retargeting_stage0_14a9a993/IKRetargeting_V3/tools/run_selected.py --binary ../stage0_dependencies/build_native38/tw_retarget --list "$f" --out "$H/raw" >"$f.log" 2>&1 &
done
wait
bash "$P" scripts/assembly_261110_stage2b/turncheck.py >"$H/turnextra.jsonl" 2>"$H/turnextra.err"

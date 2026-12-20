set -eu
export CUDA_VISIBLE_DEVICES=0 TW_CLIP=walk1828
A=scripts/assembly_261110_stage2a
O=validation_artifacts/assembly_261110_stage2a_step3b/walk
test ! -e "$O/model_0.pt"
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/walk_input.py"
for mode in probe align; do
 bash scripts/assembly_261110_stage1/python.sh "$A/run.py" --mode "$mode" --headless >"$O/$mode.log" 2>&1
done
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/align.py" >"$O/errors.log" 2>&1

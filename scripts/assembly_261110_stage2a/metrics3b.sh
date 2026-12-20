set -eu
export CUDA_VISIBLE_DEVICES=''
export TW_CLIP="$1"
A=scripts/assembly_261110_stage2a
for f in kick_metrics support; do
 bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/$f.py"
done

#!/usr/bin/env bash
set -euo pipefail
DATA=/root/gpufree-data
SITE="$DATA/conda_envs/env_isaaclab/lib/python3.11/site-packages"
export TMPDIR="$DATA/tmp"
export XDG_CACHE_HOME="$DATA/.cache"
export LD_LIBRARY_PATH="$(find "$SITE/nvidia" -maxdepth 3 -type d -name lib | paste -sd:):$SITE/cmeel.prefix/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$SITE:$SITE/cmeel.prefix/lib/python3.11/site-packages:$DATA/projects/IsaacLab/source/isaaclab:$DATA/projects/IsaacLab/source/isaaclab_assets:$DATA/projects/HUMANOID_TW/source/unitree_rl_lab:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
ulimit -c 0
exec "$DATA/isaacsim/python.sh" "$@"

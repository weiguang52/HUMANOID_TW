#!/usr/bin/env bash
set -euo pipefail
DATA=/root/gpufree-data
export PYTHONPATH="$DATA/projects/IsaacLab/source/isaaclab_rl:$DATA/projects/IsaacLab/source/isaaclab_tasks:$DATA/projects/HUMANOID_TW/source/unitree_rl_lab:${PYTHONPATH:-}"
exec "$DATA/projects/HUMANOID_TW/scripts/assembly_261110/python_isaac.sh" "$@"

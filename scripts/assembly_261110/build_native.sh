#!/usr/bin/env bash
set -euo pipefail
DATA=/root/gpufree-data
DEPS="$DATA/projects/stage0_dependencies"
UP="$DATA/projects/tw_retargeting_stage0_14a9a993/IKRetargeting_V3"
PREFIX="$DEPS/install38;$DEPS/pin38/cmeel.prefix;$DEPS/python_deps/cmeel.prefix;$DEPS/urdf_headers/cmeel.prefix"
export TMPDIR="$DATA/tmp"
export LD_LIBRARY_PATH="$DEPS/tinyxml10/cmeel.prefix/lib:$DEPS/urdf4/cmeel.prefix/lib:$DEPS/pin38/cmeel.prefix/lib:$DATA/conda_envs/env_supermimic/lib:${LD_LIBRARY_PATH:-}"
cmake -S "$UP" -B "$DEPS/build_native38" -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_PREFIX_PATH="$PREFIX" -DOPENSSL_ROOT_DIR="$DATA/conda_envs/env_isaaclab" \
 -DPython3_EXECUTABLE="$DATA/conda_envs/env_supermimic/bin/python" \
 -DPROXSUITE_INCLUDE_DIR="$DEPS/pin38/cmeel.prefix/include" \
 -DTW_SELF_COLLISION_GUARD=ON -DTW_IK_COLLISION_CONSTRAINTS=ON \
 -DTW_COLLISION_TEST_DIR="$DEPS/Collision_Detection"
cmake --build "$DEPS/build_native38" --target tw_retarget -j2

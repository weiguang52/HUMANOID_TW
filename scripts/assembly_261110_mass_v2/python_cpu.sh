#!/bin/bash
set -euo pipefail
D=/root/gpufree-data/projects/stage0_dependencies
export LD_LIBRARY_PATH="$D/tinyxml10/cmeel.prefix/lib:$D/urdf4/cmeel.prefix/lib:$D/pin38/cmeel.prefix/lib:/root/gpufree-data/conda_envs/env_supermimic/lib:${LD_LIBRARY_PATH:-}"
exec /root/gpufree-data/conda_envs/env_supermimic/bin/python "$@"

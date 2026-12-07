#!/usr/bin/env bash
set -euo pipefail
run_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$run_dir/../../../.." && pwd)"
export PYTHONPATH="$run_dir/code_v2:$run_dir/campaign:$root/HUMANO/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$HOME/.nvm/versions/node/v24.15.0/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
exec "$root/cap-sim/scripts/humano_python.sh" "$run_dir/campaign/campaign.py" "$@"

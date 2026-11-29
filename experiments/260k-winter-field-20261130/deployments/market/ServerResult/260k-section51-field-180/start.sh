#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../transformer_profiling && pwd):/data/experiments/stories260k-smoke.uMUVU05u/libs"
export PYTHONNOUSERSITE=1
exec /home/trainer/miniconda3/envs/wt103-profile/bin/python -u launch.py "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export STABLEWM_HOME="${STABLEWM_HOME:-$PWD/../pusht}"
export HYDRA_FULL_ERROR=1
exec "${CONDA_EXE:-$HOME/miniconda3/bin/conda}" run --no-capture-output -n lewm python -m maskwm.evaluate "$@"

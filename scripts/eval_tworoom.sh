#!/bin/bash

mkdir -p logs
LOG_FILE="logs/eval_tworoom_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee "$LOG_FILE") 2>&1

export STABLEWM_HOME=/root/projects/le-wm/tworoom
export HYDRA_FULL_ERROR=1
conda run -n lewm python eval.py --config-name=tworoom.yaml policy=tworoom/lewm
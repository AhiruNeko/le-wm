#!/bin/bash

mkdir -p logs
LOG_FILE="logs/eval_pusht_h10_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee "$LOG_FILE") 2>&1

export STABLEWM_HOME=/root/projects/le-wm/pusht
export HYDRA_FULL_ERROR=1
conda run -n lewm python eval.py --config-name=pusht_h10.yaml policy=pusht/lewm

mv pusht/pusht videos/pusht_h10
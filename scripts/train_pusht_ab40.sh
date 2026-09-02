#!/bin/bash

mkdir -p logs
LOG_FILE="logs/train_pusht_ab40_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee "$LOG_FILE") 2>&1

export STABLEWM_HOME=/root/projects/le-wm/pusht
export HYDRA_FULL_ERROR=1
conda run -n lewm python train.py data=pusht_ab40
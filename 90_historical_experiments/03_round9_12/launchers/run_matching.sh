#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-round912
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
mkdir -p checkpoints logs
run() {
  k=$1; g=$2
  CUDA_VISIBLE_DEVICES=$g $PY -m r912.train_matching --kind "$k" \
    --data /home/jiangtao/pamol-modlab/data --out checkpoints \
    --epochs 3 --batch 64 --lr 2e-4 --hard-prob 0.3 --seed 0 --device cuda \
    > "logs/matching_${k}.log" 2>&1
  echo "done $k"
}
run s1 0 & run s2 1 & run s3 2 & run s4 3 & run s5 4 & wait
echo ALL_MATCHING_DONE

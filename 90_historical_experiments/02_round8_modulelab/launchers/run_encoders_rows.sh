#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
mkdir -p logs checkpoints
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
export PYTHONPATH=code
run() {
  name=$1; gpu=$2; batch=$3; accum=$4; epochs=${5:-15}
  CUDA_VISIBLE_DEVICES=$gpu nohup $PY -m pmlab.train_encoder \
    --name "$name" --data data --out checkpoints --epochs "$epochs" --warmup 300 \
    --batch "$batch" --accum "$accum" --lr 2e-4 --seed 0 > "logs/encoder_${name}_rows.log" 2>&1 &
  echo "$name gpu=$gpu batch=$batch accum=$accum pid=$!"
}
run gcn 0 8 2 15
run gat 1 8 2 15
run sage 2 8 2 15
run egnn 3 4 4 15
run bilstm 4 8 2 15
run transformer 5 8 2 15
wait
echo ALL_ROWS_ENCODERS_DONE

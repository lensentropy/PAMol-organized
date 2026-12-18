#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
mkdir -p logs checkpoints
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
export PYTHONPATH=code
run() {
  name=$1; gpu=$2; epochs=${3:-120}
  CUDA_VISIBLE_DEVICES=$gpu nohup $PY -m pmlab.train_encoder \
    --name "$name" --data data --out checkpoints --epochs "$epochs" --warmup 200 \
    --batch 16 --lr 3e-4 --seed 0 > "logs/encoder_${name}.log" 2>&1 &
  echo "$name gpu=$gpu pid=$!"
}
run gcn 0 120
run gat 1 120
run sage 2 120
run egnn 3 120
run bilstm 4 120
run transformer 5 120
wait
echo ALL_ENCODERS_DONE

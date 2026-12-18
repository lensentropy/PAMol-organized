#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
mkdir -p logs checkpoints
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
export PYTHONPATH=code
run() {
  name=$1; cond=$2; gpu=$3; epochs=$4
  CUDA_VISIBLE_DEVICES=$gpu nohup $PY -m pmlab.train_generator \
    --name "$name" --cond "$cond" --data data --out checkpoints --epochs "$epochs" \
    --batch 64 --lr 1e-4 --seed 0 --val-every 10 > "logs/gen_${name}_${cond}.log" 2>&1 &
  echo "$name/$cond gpu=$gpu pid=$!"
}
run g1 mlp 0 60
run g1 concat 1 60
run g1 linear 2 60
run g2 mlp 3 60
run g3 mlp 4 60
run g4 mlp 5 100
run g5 mlp 6 100
run g6 mlp 7 100
wait
echo ALL_GENERATORS_DONE

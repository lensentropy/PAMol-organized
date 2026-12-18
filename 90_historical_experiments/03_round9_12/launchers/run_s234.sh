#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-round912
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
CUDA_VISIBLE_DEVICES=5 $PY -m r912.train_matching --kind s2 --data /home/jiangtao/pamol-modlab/data --out checkpoints --epochs 3 --batch 64 --lr 5e-4 --hard-prob 0.3 --seed 0 --device cuda > logs/matching_s2_v2.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 $PY -m r912.train_matching --kind s3 --data /home/jiangtao/pamol-modlab/data --out checkpoints --epochs 3 --batch 64 --lr 5e-4 --hard-prob 0.3 --seed 0 --device cuda > logs/matching_s3_v2.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 $PY -m r912.train_matching --kind s4 --data /home/jiangtao/pamol-modlab/data --out checkpoints --epochs 3 --batch 64 --lr 5e-4 --hard-prob 0.3 --seed 0 --device cuda > logs/matching_s4_v2.log 2>&1 &
wait
echo S234_DONE

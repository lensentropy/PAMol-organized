#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-round912
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -m r912.train_graph_matching --kind sage --mode nce --data /home/jiangtao/pamol-modlab/data --out checkpoints --epochs 2 --batch 16 --lr 1e-4 --seed 0 --device cuda --ledger logs/ledger_sage_nce.csv > logs/graph_sage_nce.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY -m r912.train_graph_matching --kind sage --mode bce --data /home/jiangtao/pamol-modlab/data --out checkpoints --epochs 2 --batch 16 --lr 1e-4 --seed 0 --device cuda --ledger logs/ledger_sage_bce.csv > logs/graph_sage_bce.log 2>&1 &
wait
echo SAGE_AB_DONE

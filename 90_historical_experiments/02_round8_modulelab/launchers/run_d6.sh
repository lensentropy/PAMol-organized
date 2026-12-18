#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
for n in g1_mlp g2_mlp g3_mlp; do
  CUDA_VISIBLE_DEVICES=5 $PY -m pmlab.diagnose_gan --ckpt "checkpoints/gen_${n}.pt" --data data --out "results/${n}_d6.json"
done

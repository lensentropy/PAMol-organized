#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
for n in g1_mlp g1_concat g1_linear g2_mlp g3_mlp g4 g5_mlp g6_mlp; do
  out="docking/full_${n}"
  $PY -m pmlab.prep_dock --model "$n" \
    --decoded "results/full_${n}/decode/decoded.csv" \
    --attempts "results/full_${n}/attempts.csv" \
    --out "$out" --workers 24 > "logs/prep_dock_${n}.log" 2>&1
  echo "done $n"
done

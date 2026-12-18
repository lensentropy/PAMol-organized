#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
for n in sage egnn; do
  out="docking/e_${n}_g1_ob"
  $PY -m pmlab.prep_dock_ob --model "e_${n}_g1" \
    --decoded "results/e_${n}_g1_test100/decode/decoded.csv" \
    --attempts "results/e_${n}_g1_test100/attempts.csv" --out "$out" --workers 16 \
    > "logs/prep_enc_${n}.log" 2>&1
  tar -czf "docking/e_${n}_g1_ob.tgz" -C "$out" ligands selected.csv
  echo "done $n"
done

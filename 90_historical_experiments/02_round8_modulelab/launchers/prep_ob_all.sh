#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
run() {
  n=$1
  $PY -m pmlab.prep_dock_ob --model "$n" \
    --decoded "results/full_${n}/decode/decoded.csv" \
    --attempts "results/full_${n}/attempts.csv" --out "docking/${n}_ob" --workers 16 \
    > "logs/prep_ob_${n}.log" 2>&1 &
  echo "$n pid=$!"
}
run g1_concat
run g1_linear
run g2_mlp
run g3_mlp
wait
run g4
run g5_mlp
run g6_mlp
wait
echo PREP_OB_DONE

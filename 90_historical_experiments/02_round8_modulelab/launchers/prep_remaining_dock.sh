#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
export PYTHONPATH=code
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
prep() {
  n=$1; src=$2
  $PY -m pmlab.prep_dock_ob --model "$n" \
    --decoded "results/${src}/decode/decoded.csv" \
    --attempts "results/${src}/attempts.csv" --out "docking/${n}_ob" --workers 16 \
    > "logs/prep_ob_${n}.log" 2>&1
  tar -czf "docking/${n}_ob.tgz" -C "docking/${n}_ob" ligands selected.csv
  echo "done $n"
}
prep e_gcn_g1 e_gcn_g1_test100
prep e_gat_g1 e_gat_g1_test100
prep e_esm2_g1 e_esm2_g1_test100
prep e_prott5_g1 e_prott5_g1_test100 & wait
prep e_bilstm_g1 e_bilstm_g1_test100
prep e_transformer_g1 e_transformer_g1_test100
prep cross_sage_g1 cross_sage_g1_test100
prep cross_sage_g6 cross_sage_g6_test100 & wait
prep cross_egnn_g1 cross_egnn_g1_test100
prep cross_egnn_g6 cross_egnn_g6_test100
prep g1_correct g1_mlp_correct_test100
prep g1_wrong g1_mlp_wrong_test100 & wait
prep g1_none g1_mlp_none_test100
prep g6_correct g6_mlp_correct_test100
prep g6_wrong g6_mlp_wrong_test100
prep g6_none g6_mlp_none_test100
echo PREP_REMAINING_DONE

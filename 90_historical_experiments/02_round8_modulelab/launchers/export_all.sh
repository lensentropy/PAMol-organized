#!/bin/bash
set -euo pipefail
cd /home/jiangtao/pamol-modlab
mkdir -p encoder_fp logs
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
export PYTHONPATH=code
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
one() {
  name=$1; ck=$2; gpu=$3
  if [ "$name" = "e0" ]; then
    CUDA_VISIBLE_DEVICES=$gpu $PY -m pmlab.export_encoder --name e0 --data data --out encoder_fp > "logs/export_${name}.log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES=$gpu $PY -m pmlab.export_encoder --name "$name" --ckpt "$ck" --data data --out encoder_fp > "logs/export_${name}.log" 2>&1 &
  fi
  echo "$name gpu=$gpu pid=$!"
}
one e0 "" 0
one prott5 checkpoints/encoder_prott5.pt 0
one gcn checkpoints/encoder_gcn.pt 1
one gat checkpoints/encoder_gat.pt 2
one sage checkpoints/encoder_sage.pt 4
one bilstm checkpoints/encoder_bilstm.pt 5
one transformer checkpoints/encoder_transformer.pt 6
one esm2 checkpoints/encoder_esm2.pt 7
wait
echo EXPORT_DONE

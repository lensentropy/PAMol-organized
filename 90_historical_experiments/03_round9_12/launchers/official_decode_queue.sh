#!/bin/bash
set -u
ROOT=/home/jiangtao/pamol-round912
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
OUT=$ROOT/results/official_protocol_25600
export PYTHONPATH=$ROOT/code
ARMS="G5v2 G6 pairedSD long_concat long_cross long_hgnn"
for arm in $ARMS; do
  while [ ! -f "$OUT/$arm/meta.json" ]; do sleep 15; done
  if [ -f "$OUT/$arm/decode/decoded.csv" ]; then
    echo "$arm decode already present"
    continue
  fi
  echo "[$(date)] launching decode $arm"
  nohup bash -c "cd $ROOT && export PYTHONPATH=$ROOT/code && exec $PY -m pmlab.decode_pool --latents $OUT/$arm/latents.npy --out $OUT/$arm/decode --workers 8" > "$OUT/logs/${arm}_decode.log" 2>&1 &
  echo "$arm decode pid=$!"
done
wait
echo "[$(date)] all decode launched"

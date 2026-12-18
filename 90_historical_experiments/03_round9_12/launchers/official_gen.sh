#!/bin/bash
set -u
ROOT=/home/jiangtao/pamol-round912
PY=/home/jiangtao/bwm-pamol/env5090/bin/python
export PYTHONPATH=$ROOT/code
OUTROOT=$ROOT/results/official_protocol_25600
mkdir -p "$OUTROOT/logs"

run_pmlab() {
  arm="$1"; gpu="$2"; ckpt="$3"; src="$4"
  out="$OUTROOT/$arm"
  log="$OUTROOT/logs/${arm}_gen.log"
  echo "[$(date)] start $arm gpu=$gpu ckpt=$ckpt src=$src" >> "$log"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -m pmlab.sample --ckpt "$ckpt" --out "$out" --attempts 25600 --seed 0 --cond-source "$src" >> "$log" 2>&1
  echo "[$(date)] done $arm rc=$?" >> "$log"
}

run_long() {
  arm="$1"; gpu="$2"; ckpt="$3"
  out="$OUTROOT/$arm"
  log="$OUTROOT/logs/${arm}_gen.log"
  echo "[$(date)] start $arm gpu=$gpu ckpt=$ckpt" >> "$log"
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -m r912.sample_official_long --ckpt "$ckpt" --out "$out" --batch 25600 --seed 0 >> "$log" 2>&1
  echo "[$(date)] done $arm rc=$?" >> "$log"
}

if [ "$1" = "gpu2" ]; then
  run_pmlab G5v2 2 /home/jiangtao/pamol-round912/checkpoints/gen_g5v2_mlp.pt e0
elif [ "$1" = "gpu4" ]; then
  run_pmlab B0 4 /home/jiangtao/pamol-modlab/checkpoints/gen_g1_mlp.pt e0
  run_pmlab SAGE 4 /home/jiangtao/pamol-modlab/checkpoints/cross_sage/gen_g1_mlp.pt sage
  run_pmlab EGNN 4 /home/jiangtao/pamol-modlab/checkpoints/cross_egnn/gen_g1_mlp.pt egnn
  run_pmlab G6 4 /home/jiangtao/pamol-modlab/checkpoints/gen_g6_mlp.pt e0
  run_pmlab pairedSD 4 /home/jiangtao/pamol-round912/checkpoints/gen_g1_pairedsd.pt e0
  run_long long_concat 4 /home/jiangtao/pamol-round912/checkpoints/long_concat/model.pt
  run_long long_cross 4 /home/jiangtao/pamol-round912/checkpoints/long_cross/model.pt
  run_long long_hgnn 4 /home/jiangtao/pamol-round912/checkpoints/long_hgnn/model.pt
else
  echo "usage: $0 gpu2|gpu4" >&2
  exit 2
fi

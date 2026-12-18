#!/usr/bin/env bash
set -euo pipefail

p="$HOME/pamol-controlled-repro-v1"
r=/dev/shm/jiangtao_pamol_controlled_v1
b="$HOME/bwm-pamol"
py="$b/env5090/bin/python"
base="$r/e0/data"
out="$p/unimol_res/official_protocol_25600/$1"
gpu=$2
ckpt=$3
cond=$4
mkdir -p "$out"
if [[ -s "$out/meta.json" ]]; then
    echo "exists $out"
    exit 0
fi
cd "$p/source/r3"
CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$p/source/r3" "$py" -m pmlab.sample \
  --ckpt "$ckpt" --data "$base" --cond-source "$cond" --cond-mode correct \
  --split test --attempts 25600 --seed 0 --out "$out" > "$out/sample.log" 2>&1

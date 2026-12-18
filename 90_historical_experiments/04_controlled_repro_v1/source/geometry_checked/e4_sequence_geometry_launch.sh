#!/usr/bin/env bash
set -euo pipefail

p="$HOME/pamol-controlled-repro-v1"
r=/dev/shm/jiangtao_pamol_controlled_v1
b="$HOME/work/pamol-legacy"
s="$p/source/geometry_checked"
data="$r/e4-geometry"

export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$s:$data/pydeps" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

if [[ ! -s "$data/inputs-v4/sequence_correction.json" ]]; then
    "$HOME/bwm-pamol/env5090/bin/python" "$s/repair_egnn_tape.py" \
        --physical "$data/inputs-v3" --original "$r/e0/data" --staging "$b/run_now/audit" \
        --tape "$b/pamol-work-20261117/PAMol-main/data/crossdock/tape_pretrained/bert-base" \
        --b0 "$r/e0/best.pt" --out "$data/inputs-v4"
fi
bash "$s/run_egnn_recheck.sh" "$data/inputs-v4"

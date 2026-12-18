#!/usr/bin/env bash
set -euo pipefail

p="$HOME/pamol-controlled-repro-v1"
r=/dev/shm/jiangtao_pamol_controlled_v1
src="$p/source/r3"
b="$HOME/bwm-pamol"
py="$b/env5090/bin/python"
logs="$p/logs/original_gan"
data="$r/e0/data"
mkdir -p "$logs"
export PYTHONPATH="$src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$r/tmp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2

train() {
    local gpu=$1 arm=$2 model=$3 condition=$4 iface=${5:-mlp} base=${6:-$data}
    if [[ -s "$logs/$arm.train.done" ]]; then return; fi
    local epochs=60 flags=(--original-critics)
    case "$model" in g4|g5v2|g6) epochs=100; flags=();; esac
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -m pmlab.train_generator --name "$model" --cond "$iface" \
      --cond-source "$condition" --data "$base" --out "$r/checkpoints/$arm" --epochs "$epochs" \
      --batch 64 --lr 1e-4 --val-every 10 --seed 0 "${flags[@]}" > "$logs/$arm.train.log" 2>&1
    date -Is > "$logs/$arm.train.done"
}

wait_all() {
    local failed=0 pid
    for pid; do if ! wait "$pid"; then failed=1; fi; done
    return "$failed"
}

if [[ ${1:-} == train ]]; then
    train 0 ORIG-B0 g0 e0 & a=$!
    (train 1 ORIG-G1 g1deep e0; train 1 ORIG-G1-C1 g1deep e0 concat) & b1=$!
    train 2 ORIG-G2 g2 e0 & c=$!
    train 3 ORIG-G3 g3 e0 & d=$!
    train 4 ORIG-D4 g0 e0 mlp "$r/d4/data" & e=$!
    train 5 ORIG-G1-C2 g1deep e0 linear & f=$!
    wait_all "$a" "$b1" "$c" "$d" "$e" "$f"
    date -Is > "$logs/independent.train.done"
    exit
fi

printf 'Run with train to start the original-forward reconstruction\n' >&2
exit 2

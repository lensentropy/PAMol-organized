#!/usr/bin/env bash
set -euo pipefail

project="$HOME/pamol-controlled-repro-v1"
run=/dev/shm/jiangtao_pamol_controlled_v1
src="$(cd -- "$(dirname -- "$0")" && pwd)"
py="$HOME/bwm-pamol/env5090/bin/python"
data="$run/e0/data"
checkpoint="$run/e0/best.pt"
logs="$project/logs/phase1"
mkdir -p "$logs" "$run/checkpoints" "$run/tmp"
export PYTHONPATH="$src" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$run/tmp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

e0_pid=$(cat "$project/manifests/e0_train.pid")
until grep -Fq '"epoch": 4, "train_loss"' "$project/logs/e0_train.log"; do
    if ! kill -0 "$e0_pid" 2>/dev/null; then
        printf '%s\n' 'B0 conditioner process exited before all four epochs completed' >&2
        exit 1
    fi
    sleep 20
done
test -s "$checkpoint"
if [[ ! -s "$data/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 "$py" "$src/export_conditioner.py" --checkpoint "$checkpoint" --output "$data" \
        > "$logs/export_e0.log" 2>&1
fi

run_job() {
    local gpu=$1 arm=$2 model=$3 cond=${4:-mlp}
    local out="$run/checkpoints/$arm" epochs batch accum cache=()
    local memory_used
    if [[ -f "$logs/$arm.done" ]]; then return; fi
    until memory_used=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits) && [[ "$memory_used" -lt 400 ]]; do
        sleep 30
    done
    printf '%s %s GPU %s\n' "$(date -Is)" "$arm" "$gpu"
    export CUDA_VISIBLE_DEVICES="$gpu"
    if [[ "$arm" == E* ]]; then
        epochs=15; batch=8; accum=2
        case "$model" in
            egnn) batch=4; accum=4;;
            esm2) epochs=12; cache=(--cache-name esm2_640);;
            prott5) epochs=12; cache=(--cache-name prott5_1024);;
        esac
        "$py" -m pmlab.train_encoder --name "$model" --data "$data" --mcf "$checkpoint" --out "$out" \
            --epochs "$epochs" --batch "$batch" --accum "$accum" --warmup 300 --lr 2e-4 --seed 0 "${cache[@]}"
        "$py" -m pmlab.export_encoder --name "$model" --data "$data" --mcf "$checkpoint" \
            --ckpt "$out/encoder_$model.pt" --out "$data/encoder_fp" --batch 16
    elif [[ "$arm" == D4 ]]; then
        "$py" "$src/fit_conditioner.py" --mode d4 --b0 "$checkpoint" --output "$run/d4" --epochs 4
        "$py" "$src/export_conditioner.py" --checkpoint "$run/d4/best.pt" --output "$run/d4/data"
        "$py" -m pmlab.train_generator --name g1 --data "$run/d4/data" --out "$out" --epochs 60 --val-every 10
    else
        epochs=60
        case "$model" in g4|g5v2|g6) epochs=100;; esac
        "$py" -m pmlab.train_generator --name "$model" --cond "$cond" --data "$data" --out "$out" \
            --epochs "$epochs" --batch 64 --lr 1e-4 --seed 0 --val-every 10
    fi
    date -Is > "$logs/$arm.done"
}

lane() {
    local gpu=$1 armspec arm model cond
    shift
    for armspec in "$@"; do
        IFS=: read -r arm model cond <<< "$armspec"
        (run_job "$gpu" "$arm" "$model" "${cond:-mlp}") > "$logs/$arm.log" 2>&1
    done
}

lane 0 E1:gcn E2:gat G1-C1:g1:concat & pid0=$!
lane 1 E3:sage E4:egnn & pid1=$!
lane 2 E5:esm2 E6:prott5 G1-C2:g1:linear & pid2=$!
lane 3 E7:bilstm E8:transformer & pid3=$!
lane 4 G1:g1 G2:g2 G3:g3 & pid4=$!
lane 5 G5:g5v2 G6:g6 & pid5=$!
lane 6 G4:g4 D4:g1 & pid6=$!

failed=0
for pid in "$pid0" "$pid1" "$pid2" "$pid3" "$pid4" "$pid5" "$pid6"; do
    if ! wait "$pid"; then failed=1; fi
done
if ((failed)); then
    printf '%s\n' "Training lane failure. See $logs" >&2
    exit 1
fi
date -Is > "$logs/phase1.done"

#!/usr/bin/env bash
set -euo pipefail

runtime=/dev/shm/jiangtao_pamol_controlled_v1
project="$HOME/pamol-controlled-repro-v1"
probe="$runtime/e4-geometry"
tools="$probe/tools/runtime"
py="$HOME/bwm-pamol/env5090/bin/python"
legacy="$HOME/work/pamol-legacy/run_now"
source="$project/source/geometry_checked"
inputs="$probe/inputs-v3"

export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$source" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$runtime/tmp" LD_LIBRARY_PATH="$tools/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ ! -s "$inputs/coordinate_alignment.json" ]]; then
    "$py" "$source/rebuild_egnn_coordinates.py" \
        --base "$runtime/e0/data" --graphs "$legacy/features/hgnn_graphs" \
        --pdb-root "$HOME/datasets/crossdocked/base/crossdocked_pocket10" \
        --graph-code "$legacy/pamol_hgnn_mcf_v8.py" --dssp "$tools/usr/bin/mkdssp" \
        --b0 "$runtime/e0/best.pt" --out "$inputs"
fi
bash "$source/run_egnn_recheck.sh" "$inputs"

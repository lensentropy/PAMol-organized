#!/bin/bash
# Step 1: one coherent 3x3 prior-head x condition ablation with the final architecture
# (residual flow + OT coupling + size token, 128-d PCA), identical budget for every cell.
set -euo pipefail
PY=/root/autodl-tmp/envs/pamol-4090/bin/python
cd /root/autodl-tmp/work/fm

TAG=${TAG:-abl}
STEPS=${STEPS:-15000}
mkdir -p "runs/$TAG"

for head in flowres gauss point; do
  for cond in hgnn tape none; do
    echo "=== $head / $cond"
    "$PY" train.py --head "$head" --cond "$cond" --steps "$STEPS" --lr 1.5e-4 \
        --width 1024 --depth 4 --ot --size --proj proj_k128.npz --val 4000 \
        --out "runs/$TAG/${head}_${cond}"
  done
done
echo "STEP1 TRAIN DONE"

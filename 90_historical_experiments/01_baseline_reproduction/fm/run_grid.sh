#!/bin/bash
# Prior-head x condition ablation grid, in the PCA subspace.
#   TAG=pca128 PROJ=proj_k128.npz bash run_grid.sh
set -euo pipefail
PY=/root/autodl-tmp/envs/pamol-4090/bin/python
cd /root/autodl-tmp/work/fm

STEPS=${STEPS:-10000}
PROJ=${PROJ:-proj_k128.npz}
TAG=${TAG:-pca128}
mkdir -p "runs/$TAG"

for head in flow gauss point; do
  for cond in hgnn tape none; do
    echo "=== head=$head cond=$cond proj=$PROJ"
    "$PY" train.py --head "$head" --cond "$cond" --steps "$STEPS" --proj "$PROJ" \
        --out "runs/$TAG/${head}_${cond}"
  done
done
echo "GRID DONE $TAG"

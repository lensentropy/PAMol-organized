#!/bin/bash
# Screen all 9 ablation cells without docking: sample -> decode -> diagnostics.
#   TAG=pca128 N=30 bash screen_all.sh
set -euo pipefail
PY=/root/autodl-tmp/envs/pamol-4090/bin/python
PYT=/root/autodl-tmp/envs/pamol-ddc/bin/python
FM=/root/autodl-tmp/work/fm
N=${N:-30}
TAG=${TAG:-pca128}
cd "$FM"

for head in flow gauss point; do
  for cond in hgnn tape none; do
    NAME=${TAG}_${head}_${cond}
    POOL=$FM/pools/$NAME
    [ -f "runs/$TAG/${head}_${cond}/ckpt_best.pt" ] || { echo "skip $NAME (no ckpt)"; continue; }
    if [ ! -f "$POOL/latents.npy" ]; then
      echo "=== sample $NAME"
      "$PY" sample.py --ckpt "runs/$TAG/${head}_${cond}/ckpt_best.pt" --n "$N" \
          --steps 50 --cfg 1.0 --out "$POOL"
    fi
    if [ ! -f "$POOL/smiles.json" ]; then
      echo "=== decode $NAME"
      "$PYT" /root/autodl-tmp/work/decode_only.py --dir "$POOL" > "$POOL/decode.log" 2>&1
    fi
    echo "=== diagnose $NAME"
    "$PY" diagnose.py --pool "$POOL" 2>/dev/null | tail -22
  done
done
echo "SCREEN DONE $TAG"

#!/bin/bash
# Step 2: the main comparison. Same model, two size regimes:
#   g27 -> molecules at the paper GAN's size (HA ~27), local-box protocol
#   r16 -> molecules at the reference-ligand size (HA ~16), local-box protocol
# Calibrated on 2026-12-07: size token 35 -> HA 27, 20 -> HA 16.
set -euo pipefail
PY=/root/autodl-tmp/envs/pamol-4090/bin/python
PYT=/root/autodl-tmp/envs/pamol-ddc/bin/python
cd /root/autodl-tmp/work/fm

CK=${CK:-runs/abl/flowres_hgnn/ckpt_best.pt}
[ -f "$CK" ] || { echo "missing $CK"; exit 1; }

for cfg in "g27:35" "r16:20"; do
  NAME=${cfg%%:*}; V=${cfg#*:}
  POOL=pools/main_$NAME
  echo "=== $NAME (size token $V)"
  [ -f "$POOL/latents.npy" ] || "$PY" sample.py --ckpt "$CK" --n 30 --size-mode value --size-v "$V" --out "$POOL"
  [ -f "$POOL/smiles.json" ] || "$PYT" decode_pool.py --dir "$POOL" > "$POOL/decode.log" 2>&1
  cat "$POOL/metrics.json"
  [ -f "$POOL/dock.json" ] || "$PY" dock_pool_fast.py --dir "$POOL" --index test47_index.json \
      --limit 10 --workers 12 --timeout 90 --out "$POOL/dock.json"
  "$PY" score_stratified.py --pool "$POOL"
done
echo "STEP2 DONE"

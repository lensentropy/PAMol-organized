#!/bin/bash
# Sample + decode every ablation cell at the pocket-appropriate size (reference ligand HA),
# then rebuild the table. Run after run_step1.sh finishes.
set -euo pipefail
PY=/root/autodl-tmp/envs/pamol-4090/bin/python
PYT=/root/autodl-tmp/envs/pamol-ddc/bin/python
cd /root/autodl-tmp/work/fm

N=${N:-20}
for head in flowres gauss point; do
  for cond in hgnn tape none; do
    NAME=abl_${head}_${cond}
    CK=runs/abl/${head}_${cond}/ckpt_best.pt
    POOL=pools/$NAME
    [ -f "$CK" ] || { echo "skip $NAME (no ckpt)"; continue; }
    echo "=== $NAME"
    [ -f "$POOL/latents.npy" ] || "$PY" sample.py --ckpt "$CK" --n "$N" --size-mode ref --out "$POOL" >/dev/null
    [ -f "$POOL/smiles.json" ] || "$PYT" decode_pool.py --dir "$POOL" > "$POOL/decode.log" 2>&1
    "$PY" diagnose.py --pool "$POOL" 2>/dev/null | grep -E "validity|qed|pocket_anova" | tr "\n" " "
    echo
  done
done
"$PY" manifold_check.py --pool pools/abl_flowres_hgnn --pool pools/abl_flowres_tape \
    --pool pools/abl_flowres_none --pool pools/abl_gauss_hgnn --pool pools/abl_gauss_tape \
    --pool pools/abl_gauss_none --pool pools/abl_point_hgnn --pool pools/abl_point_tape \
    --pool pools/abl_point_none 2>&1 | tail -10
"$PY" table.py --tag abl
echo "ABLATION SCREEN DONE"

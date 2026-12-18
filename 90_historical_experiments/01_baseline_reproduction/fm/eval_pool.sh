#!/bin/bash
# sample -> decode -> local-box dock -> score, for one trained cell.
#   bash eval_pool.sh flow_hgnn [n_per_pocket] [cfg]
set -euo pipefail
NAME=${1:?usage: eval_pool.sh <run_name> [n] [cfg]}
N=${2:-30}
CFG=${3:-1.0}
PY=/root/autodl-tmp/envs/pamol-4090/bin/python
PYT=/root/autodl-tmp/envs/pamol-ddc/bin/python
FM=/root/autodl-tmp/work/fm
POOL=$FM/pools/$NAME
cd "$FM"

case "$NAME" in
  flow_*)  STEPS=50 ;;
  *)       STEPS=50 ;;
esac

if [ ! -f "runs/$NAME/ckpt_best.pt" ]; then echo "missing ckpt for $NAME"; exit 1; fi

if [ ! -f "$POOL/latents.npy" ]; then
  echo "[1/4] sample $NAME"
  "$PY" sample.py --ckpt "runs/$NAME/ckpt_best.pt" --n "$N" --steps "$STEPS" --cfg "$CFG" --out "$POOL"
fi

if [ ! -f "$POOL/smiles.json" ]; then
  echo "[2/4] decode"
  "$PYT" /root/autodl-tmp/work/decode_only.py --dir "$POOL" > "$POOL/decode.log" 2>&1
  tail -12 "$POOL/decode.log"
fi

if [ ! -f "$POOL/dock.json" ]; then
  echo "[3/4] dock (local box, vina, exh 8)"
  "$PY" /root/autodl-tmp/work/dock_dev_validate.py --dir "$POOL" \
      --index "$FM/test47_index.json" --limit "$N" --workers 14 --out "$POOL/dock.json"
fi

echo "[4/4] score"
"$PY" score_pool.py --pool "$POOL" --index "$FM/test47_index.json"
"$PY" diagnose.py --pool "$POOL" || true

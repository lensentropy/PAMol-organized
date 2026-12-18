#!/bin/bash
# Step 3: the paper's own unit. qvina2.1, 126 A cube, exhaustiveness 16, 3 molecules per pocket,
# HighAff against the reference ligands re-docked under the same protocol.
set -euo pipefail
PY=/root/autodl-tmp/envs/pamol-4090/bin/python
cd /root/autodl-tmp/work/fm

POOL=${POOL:-pools/main_g27}
[ -f "$POOL/smiles.json" ] || { echo "missing $POOL/smiles.json"; exit 1; }

"$PY" make_pairs.py --pool "$POOL" --per-pocket 3 --out pairs_paper.json
"$PY" /root/autodl-tmp/work/dock_qvina2_paper_protocol.py \
    --pairs pairs_paper.json --size 126 --exhaustiveness 16 --workers 14 --timeout 1800 \
    --out paper_$POOL.json 2>&1 | tail -8
echo "STEP3 DONE -> paper_$POOL.json"

"""Turn a pool into the {key, smiles} pair list the paper-protocol docker expects.

    python make_pairs.py --pool pools/abl_g27 --per-pocket 3 --out pairs_paper.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--per-pocket", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    p = Path(args.pool)
    keys = json.loads((p / "keys.json").read_text())
    smiles = json.loads((p / "smiles.json").read_text())
    ids = np.load(p / "pocket_index.npy")

    pairs = []
    for row in np.unique(ids):
        n = 0
        for i in np.flatnonzero(ids == row):
            s = smiles[i] if i < len(smiles) else None
            if not s:
                continue
            pairs.append({"key": keys[int(row)], "smiles": s})
            n += 1
            if n >= args.per_pocket:
                break
    Path(args.out).write_text(json.dumps(pairs))
    print(f"{len(pairs)} pairs over {len(set(p['key'] for p in pairs))} pockets -> {args.out}")


if __name__ == "__main__":
    main()

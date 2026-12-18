"""Convert the V1 (paper GAN) reproduction pool into the standard pool layout so it can be docked
under exactly the same protocol as the new priors.

    python make_v1_pool.py --out pools/v1_gan
"""
import argparse
import json
from pathlib import Path

import numpy as np

SRC = "/root/autodl-tmp/work/pamol_results/V1_original_reproduction/generated_molecules/reproduction_pool_smiles.json"
MAN = "/root/autodl-tmp/work/independent/manifest.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/autodl-tmp/work/fm/pools/v1_gan")
    ap.add_argument("--per-pocket", type=int, default=10)
    args = ap.parse_args()

    pool = json.loads(Path(SRC).read_text())
    man = json.loads(Path(MAN).read_text())
    keys = [e["key"] for e in man]

    smiles, ids = [], []
    for pos in range(len(man)):
        lst = pool.get(str(pos)) or pool.get(pos) or []
        lst = [s for s in lst if s][: args.per_pocket]
        smiles.extend(lst)
        ids.extend([pos] * len(lst))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "smiles.json").write_text(json.dumps(smiles))
    np.save(out / "pocket_index.npy", np.asarray(ids, np.int32))
    (out / "keys.json").write_text(json.dumps(keys))
    (out / "meta.json").write_text(json.dumps({
        "source": SRC, "per_pocket_cap": args.per_pocket,
        "pockets": len(keys), "molecules": len(smiles),
    }, indent=1))
    print(f"wrote {len(smiles)} molecules over {len(set(ids))} pockets -> {out}")


if __name__ == "__main__":
    main()

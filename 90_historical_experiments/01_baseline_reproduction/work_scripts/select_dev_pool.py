"""Does descriptor selection help on dev? Generate K donors per pocket, keep the top-3 by the
validated rings+HA composite, and dock only those.

Selection uses nothing but 2D descriptors of the generated molecules, so it is legal at generation
time; the comparison is against the same generator without selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    d = Path(args.dir)
    lat = np.load(d / "latents.npy").reshape(-1, 512)
    ids = np.load(d / "pocket_index.npy")
    smis = json.loads((d / "smiles.json").read_text())

    keep = []
    for pid in np.unique(ids):
        idx = np.flatnonzero(ids == pid)
        rows = []
        for i in idx:
            m = Chem.MolFromSmiles(smis[i]) if i < len(smis) else None
            if m is None:
                continue
            rows.append((int(rdMolDescriptors.CalcNumRings(m)), m.GetNumHeavyAtoms(), int(i)))
        if not rows:
            continue
        rings = np.array([r[0] for r in rows], float)
        ha = np.array([r[1] for r in rows], float)
        z = (rings - rings.mean()) / (rings.std() or 1.0) + (ha - ha.mean()) / (ha.std() or 1.0)
        order = np.argsort(-z)[: args.top]
        keep.extend([rows[j][2] for j in order])

    out = d / "selected"
    out.mkdir(exist_ok=True)
    np.save(out / "latents.npy", lat[keep].astype(np.float32))
    np.save(out / "pocket_index.npy", ids[keep])
    (out / "smiles.json").write_text(json.dumps([smis[i] for i in keep]))
    print(f"kept {len(keep)} of {len(ids)} molecules -> {out}")


if __name__ == "__main__":
    main()

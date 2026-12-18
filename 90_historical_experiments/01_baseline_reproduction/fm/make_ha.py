"""Heavy-atom count per row, for size-conditioned generation and size-matched evaluation.

    features/ha_train.npy  (99981,) int16, aligned with staging_train.csv
    features/ha_test.npy   (100,)   int16, aligned with staging_test.csv
"""
import csv
import json

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
AUDIT = "/root/autodl-tmp/pamol_run_now/audit/"
F = "/root/autodl-tmp/pamol_run_now/features/"


def collect(path):
    rows = list(csv.DictReader(open(path)))
    ha = np.zeros(len(rows), np.int16)
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r["smiles"]) if r.get("smiles") else None
        if m is not None:
            ha[i] = m.GetNumHeavyAtoms()
    return ha


def main():
    tr = collect(AUDIT + "staging_train.csv")
    te = collect(AUDIT + "staging_test.csv")
    np.save(F + "ha_train.npy", tr)
    np.save(F + "ha_test.npy", te)
    man = json.load(open("/root/autodl-tmp/work/independent/manifest.json"))
    ref = te[[int(e["tape_row"]) for e in man]]
    print(f"train HA: median {np.median(tr[tr > 0]):.0f} mean {tr[tr > 0].mean():.1f} "
          f"range {tr[tr > 0].min()}-{tr.max()}")
    print(f"test  HA: median {np.median(ref):.0f} mean {ref.mean():.1f} "
          f"(47 reference ligands)")
    print("saved ha_train.npy / ha_test.npy")


if __name__ == "__main__":
    main()

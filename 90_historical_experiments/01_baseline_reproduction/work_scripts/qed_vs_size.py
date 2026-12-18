"""QED vs ligand size in the training data: are the paper's two headline metrics compatible?

If large ligands in CrossDocked are systematically non-drug-like, then a model cannot simultaneously
reach high QED and beat large reference ligands, and the paper's joint numbers need explanation.
"""
import csv
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
test = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))


def stats(rs, label):
    bins = {}
    for r in rs:
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        k = m.GetNumHeavyAtoms()
        b = (k // 5) * 5
        bins.setdefault(b, []).append(QED.qed(m))
    print(f"\n{label}")
    print(f"{'HA bin':>8} {'n':>7} {'mean QED':>9} {'p90 QED':>8}")
    for b in sorted(bins):
        v = np.array(bins[b])
        print(f"{b:>5}-{b+4:<3} {len(v):>7} {v.mean():>9.3f} {np.quantile(v, 0.9):>8.3f}")


stats(rows, "training ligands (53,268)")
stats(test, "test reference ligands (47)")

# how many training ligands clear the paper's QED at each size
print("\nfraction of training ligands with QED >= 0.778:")
ha, q = [], []
for r in rows:
    m = Chem.MolFromSmiles(r["smiles"])
    if m is None:
        continue
    ha.append(m.GetNumHeavyAtoms())
    q.append(QED.qed(m))
ha, q = np.array(ha), np.array(q)
for lo, hi in ((15, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 60)):
    m = (ha >= lo) & (ha <= hi)
    print(f"  HA {lo}-{hi}: {(q[m] >= 0.778).mean() * 100:5.1f}%  (n={m.sum()})")

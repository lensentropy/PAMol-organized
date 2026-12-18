"""Quantitative ceiling: what mean QED can a size-faithful generator reach on these 47 pockets?

For each test pocket we know the reference ligand size. A model that competes for binding must emit
molecules of comparable size, so the best available QED for that pocket is bounded by the QED of
training ligands of that size. Compute
  (a) mean QED of training ligands within +-2 heavy atoms of each pocket's reference size,
  (b) the same restricted to the top decile of QED (cherry-picking conditions),
and average over the 47 pockets with their reference-size weighting.
"""
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
test = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))

ha, q = [], []
for r in rows:
    m = Chem.MolFromSmiles(r["smiles"])
    if m is None:
        continue
    ha.append(m.GetNumHeavyAtoms())
    q.append(QED.qed(m))
ha, q = np.array(ha), np.array(q)

print(f"training ligands {len(ha)} | QED mean {q.mean():.3f}")
pocket_means, pocket_top, sizes = [], [], []
for r in test:
    m = Chem.MolFromSmiles(r["smiles"])
    if m is None:
        continue
    k = m.GetNumHeavyAtoms()
    sel = (ha >= k - 2) & (ha <= k + 2)
    if sel.sum() < 20:
        sel = (ha >= k - 4) & (ha <= k + 4)
    if sel.sum() < 20:
        continue
    v = q[sel]
    pocket_means.append(v.mean())
    pocket_top.append(np.quantile(v, 0.9))
    sizes.append(k)

pocket_means = np.array(pocket_means)
pocket_top = np.array(pocket_top)
sizes = np.array(sizes)
print(f"pockets with enough same-size training ligands: {len(sizes)}")
print(f"(a) size-faithful mean QED      : {pocket_means.mean():.3f}")
print(f"(b) size-faithful top-decile QED: {pocket_top.mean():.3f}")
print(f"    paper reports               : 0.778")
print(f"    gap (b vs paper)            : {0.778 - pocket_top.mean():+.3f}")

# what fraction of pockets even allow QED 0.778 at their reference size?
allow = []
for r in test:
    m = Chem.MolFromSmiles(r["smiles"])
    if m is None:
        continue
    k = m.GetNumHeavyAtoms()
    sel = (ha >= k - 2) & (ha <= k + 2)
    if sel.sum() < 20:
        continue
    allow.append(float(np.quantile(q[sel], 0.9) >= 0.778))
print(f"pockets where the 90th-percentile same-size ligand reaches QED 0.778: "
      f"{np.mean(allow) * 100:.0f}% ({int(np.sum(allow))}/{len(allow)})")

json.dump({"size_faithful_mean": float(pocket_means.mean()),
           "size_faithful_p90": float(pocket_top.mean()),
           "pockets": len(sizes),
           "frac_pockets_can_reach_0778": float(np.mean(allow))},
          open(W / "qed_ceiling.json", "w"), indent=1)

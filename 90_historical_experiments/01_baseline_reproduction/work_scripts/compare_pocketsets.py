"""Why is the dev ΔVina (+0.92) so much worse than the test ΔVina (+0.12)?

Compares the two pocket sets on things the generator cannot control: reference ligand size, QED,
LogP, and reference docking strength.
"""
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")

split = json.load(open(W / "dev_split/dev_split.json"))
dev_rows = [int(r) for r in split["dev_rows"]]
idx = json.loads((W / "dev_docking/index.json").read_text())
dev_eval = [int(r) for r in dev_rows if str(r) in idx]

rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
test_rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))


def stats(smiles, name, refs=None):
    ha, qed, logp = [], [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ha.append(m.GetNumHeavyAtoms())
        qed.append(QED.qed(m))
        logp.append(Descriptors.MolLogP(m))
    print(f"{name}: n={len(ha)} | HA median {np.median(ha):.0f} mean {np.mean(ha):.1f} | "
          f"QED {np.mean(qed):.3f} | LogP {np.mean(logp):.2f}", end="")
    if refs is not None:
        print(f" | reference Vina {np.mean(refs):.3f}")
    else:
        print()


stats([rows[i]["smiles"] for i in dev_eval], "dev (20 evaluated)",
      [idx[str(i)]["ref_vina"] for i in dev_eval])
stats([r["smiles"] for r in test_rows], "official test (46)",
      [v["ref_vina"] for v in json.load(open(W / "docking/reference_docking_125.json")).values()])

# how good are the borrowed donors relative to the pocket's own ligand?
print("\nreference strength buckets:")
print(f"  dev  min {min(idx[str(i)]['ref_vina'] for i in dev_eval):.2f} "
      f"max {max(idx[str(i)]['ref_vina'] for i in dev_eval):.2f}")

"""Do we even have candidate conditions for the big pockets?

For the pockets whose reference ligand is 41+ heavy atoms, count how many training ligands are
close in size at various QED thresholds. If the pool is empty at QED>=0.7 but non-empty at 0.4,
the prior is simply starved, not wrong.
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
targets = json.load(open(W / "adapter_data/size_targets.json"))["targets"]

ha = np.array([(Chem.MolFromSmiles(r["smiles"]).GetNumHeavyAtoms()
                if Chem.MolFromSmiles(r["smiles"]) else 0) for r in rows])
qed = np.array([(QED.qed(Chem.MolFromSmiles(r["smiles"]))
                 if Chem.MolFromSmiles(r["smiles"]) else 0) for r in rows])

print(f"training ligands: {len(ha)} | HA mean {ha.mean():.1f} | HA>=38: {(ha>=38).sum()} | "
      f"HA>=41: {(ha>=41).sum()} | HA>=45: {(ha>=45).sum()}")
print(f"  HA>=38 & QED>=0.7: {((ha>=38)&(qed>=0.7)).sum()} | HA>=38 & QED>=0.5: {((ha>=38)&(qed>=0.5)).sum()}")
print(f"  HA>=41 & QED>=0.6: {((ha>=41)&(qed>=0.6)).sum()} | HA>=41 & QED>=0.4: {((ha>=41)&(qed>=0.4)).sum()}")

print("\nlarge test pockets:")
for i, t in targets.items():
    if t["true_ha"] < 38:
        continue
    r = test[int(i)]
    lo, hi = t["pred_ha"] - 5, t["pred_ha"] + 5
    n_any = int(((ha >= lo) & (ha <= hi)).sum())
    n_q7 = int(((ha >= lo) & (ha <= hi) & (qed >= 0.7)).sum())
    n_q5 = int(((ha >= lo) & (ha <= hi) & (qed >= 0.5)).sum())
    print(f"  row {i:>2} {r['pdb_path'].split('/')[0][:28]:<28} true {t['true_ha']:>2} "
          f"pred {t['pred_ha']:>5.1f} | candidates in [{lo:.0f},{hi:.0f}]: "
          f"any {n_any:>5} qed>=0.7 {n_q7:>4} qed>=0.5 {n_q5:>4}")

"""What does descriptor-based selection cost in drug-likeness?

Selection by ring/size descriptors improves Vina but may select bigger, greasier molecules.
Compute QED/SA/LogP/diversity on the selected subsets of the QED>=0.6 pool.
"""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
sc = json.load(open("/root/autodl-tmp/work/docking/gen_scores_qed.json"))

by_pocket = {}
for r in sc:
    if r["score"] is None:
        continue
    m = Chem.MolFromSmiles(r["smiles"])
    if m is None:
        continue
    by_pocket.setdefault(r["row"], []).append({
        "smi": r["smiles"], "mol": m, "vina": r["score"],
        "rings": rdMolDescriptors.CalcNumRings(m), "HA": m.GetNumHeavyAtoms(),
        "aromatic": rdMolDescriptors.CalcNumAromaticRings(m),
        "fsp3": rdMolDescriptors.CalcFractionCSP3(m), "HBD": rdMolDescriptors.CalcNumHBD(m),
    })


def composite(items):
    z = []
    for n, sign in (("rings", 1), ("HA", 1), ("aromatic", 1), ("fsp3", -1), ("HBD", -1)):
        x = np.array([it[n] for it in items], float)
        z.append(sign * (x - x.mean()) / (x.std() or 1.0))
    return sum(z)


def metrics(items):
    mols = [it["mol"] for it in items]
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in mols]
    sims = [DataStructs.TanimotoSimilarity(fps[a], fps[b])
            for a in range(len(fps)) for b in range(a + 1, len(fps))]
    return {
        "n": len(mols),
        "vina": round(float(np.mean([it["vina"] for it in items])), 3),
        "qed": round(float(np.mean([QED.qed(m) for m in mols])), 4),
        "logp": round(float(np.mean([Descriptors.MolLogP(m) for m in mols])), 3),
        "ha": round(float(np.mean([m.GetNumHeavyAtoms() for m in mols])), 1),
        "diversity": round(1 - float(np.mean(sims)), 4) if sims else None,
    }


print(f"{'selection':>14} " + " ".join(f"{k:>9}" for k in ("vina", "qed", "logp", "ha", "diversity", "n")))
allitems = [it for v in by_pocket.values() for it in v]
m = metrics(allitems)
print(f"{'all':>14} " + " ".join(f"{str(m[k]):>9}" for k in ("vina", "qed", "logp", "ha", "diversity", "n")))

for k in (20, 10, 5):
    sel = []
    for row, items in by_pocket.items():
        order = np.argsort(-composite(items))[:k]
        sel.extend([items[i] for i in order])
    m = metrics(sel)
    print(f"{'composite top-' + str(k):>14} " + " ".join(
        f"{str(m[kk]):>9}" for kk in ("vina", "qed", "logp", "ha", "diversity", "n")))

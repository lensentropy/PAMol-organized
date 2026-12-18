"""Do cheap descriptors predict Vina? (free test on the 1,166 already-docked molecules)

If any descriptor correlates with binding, it becomes a zero-cost selector; if none does, only a
learned surrogate or docking itself can rank candidates.
"""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")
sc = json.load(open("/root/autodl-tmp/work/docking/gen_scores_qed.json"))

feats = {}
for r in sc:
    if r["score"] is None:
        continue
    m = Chem.MolFromSmiles(r["smiles"])
    if m is None:
        continue
    d = {
        "HA": m.GetNumHeavyAtoms(),
        "MW": Descriptors.MolWt(m),
        "logP": Descriptors.MolLogP(m),
        "QED": QED.qed(m),
        "TPSA": Descriptors.TPSA(m),
        "rotb": rdMolDescriptors.CalcNumRotatableBonds(m),
        "rings": rdMolDescriptors.CalcNumRings(m),
        "aromatic": rdMolDescriptors.CalcNumAromaticRings(m),
        "HBD": rdMolDescriptors.CalcNumHBD(m),
        "HBA": rdMolDescriptors.CalcNumHBA(m),
        "fsp3": rdMolDescriptors.CalcFractionCSP3(m),
        "vina": r["score"],
    }
    for k, v in d.items():
        feats.setdefault(k, []).append(v)

arr = {k: np.array(v, dtype=float) for k, v in feats.items()}
v = arr.pop("vina")
print(f"n = {len(v)}, mean vina {v.mean():.3f}")
out = {}
for k, x in arr.items():
    rho, p = spearmanr(x, v)
    out[k] = (float(rho), float(p))
    print(f"  {k:>9}: spearman {rho:+.3f} (p={p:.1e})")

best = max(out.items(), key=lambda kv: abs(kv[1][0]))
print(f"\nstrongest: {best[0]} rho={best[1][0]:+.3f} -> "
      f"{'usable' if abs(best[1][0]) > 0.25 else 'too weak to select with'}")
Path("/root/autodl-tmp/work/docking/descriptor_corr.json").write_text(
    json.dumps({k: {"rho": r, "p": p} for k, (r, p) in out.items()}, indent=1))

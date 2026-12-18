"""Early read: is a cross-pocket Vina scorer learnable from the surrogate dockings so far?

Reconstructs scores from the output files (md5 names) and runs leave-one-pocket-out CV on whatever
molecules are already docked. If CV Spearman is near zero, the scorer idea is dead and no more
docking should be spent on it.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
ROOT = W / "surrogate"
pat = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")


def feats(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return [m.GetNumHeavyAtoms(), Descriptors.MolWt(m), Descriptors.MolLogP(m), QED.qed(m),
            Descriptors.TPSA(m), rdMolDescriptors.CalcNumRotatableBonds(m),
            rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m),
            rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcFractionCSP3(m)]


rows = []
for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    smf, mf = d / "smiles.json", d / "meta.json"
    if not (smf.exists() and mf.exists()):
        continue
    meta = json.loads(mf.read_text())
    for s in json.loads(smf.read_text()):
        f = d / f"{hashlib.md5(s.encode()).hexdigest()[:12]}_out.pdbqt"
        if not f.exists():
            continue
        m = pat.search(f.read_text(errors="replace"))
        if not m:
            continue
        rows.append({"key": meta["key"], "row": meta["row"], "smiles": s, "vina": float(m.group(1))})

print(f"recovered {len(rows)} docked molecules / {len(set(r['key'] for r in rows))} pockets")

X, y, g = [], [], []
for r in rows:
    f = feats(r["smiles"])
    if f is None:
        continue
    X.append(f)
    y.append(r["vina"])
    g.append(r["key"])
X, y, g = np.array(X), np.array(y), np.array(g)
print(f"vina mean {y.mean():.3f} sd {y.std():.3f}")

pockets = sorted(set(g))
if len(pockets) < 8:
    print("too few pockets")
    raise SystemExit

best = (None, -99)
for a in (0.3, 1, 3, 10, 30, 100):
    pred = np.full(len(y), np.nan)
    for k in pockets:
        tr, te = g != k, g == k
        if tr.sum() < 10:
            continue
        pred[te] = Ridge(alpha=a).fit(X[tr], y[tr]).predict(X[te])
    ok = np.isfinite(pred)
    rho, p = spearmanr(pred[ok], y[ok])
    print(f"  alpha {a:>5}: LOO-pocket Spearman {rho:+.3f} (p={p:.1e}) MAE "
          f"{np.mean(np.abs(pred[ok] - y[ok])):.2f}")
    if rho > best[1]:
        best = (a, rho)
print(f"\nbest alpha {best[0]} rho {best[1]:+.3f} -> "
      f"{'usable' if best[1] > 0.25 else 'NOT usable'}")
json.dump({"n": len(y), "pockets": len(pockets), "best_alpha": best[0],
           "cv_spearman": float(best[1])},
          open(W / "surrogate/early_read.json", "w"), indent=1)

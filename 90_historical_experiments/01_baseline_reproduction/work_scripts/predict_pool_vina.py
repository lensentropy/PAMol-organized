"""Predict which candidate pool should dock best, without docking it.

Within-pocket Vina correlates with a descriptor composite at rho=-0.44. Fit that relation on the
1,166 docked molecules (pocket fixed effects), then score the alternative pools and report their
predicted mean Vina + the composite distribution. Used to pick the next pool to dock.
"""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from sklearn.linear_model import LinearRegression

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")


def desc(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return {
        "rings": rdMolDescriptors.CalcNumRings(m),
        "HA": m.GetNumHeavyAtoms(),
        "aromatic": rdMolDescriptors.CalcNumAromaticRings(m),
        "fsp3": rdMolDescriptors.CalcFractionCSP3(m),
        "HBD": rdMolDescriptors.CalcNumHBD(m),
        "qed": QED.qed(m),
        "logp": Descriptors.MolLogP(m),
    }


def composite(items):
    z = []
    for n, sign in (("rings", 1), ("HA", 1), ("aromatic", 1), ("fsp3", -1), ("HBD", -1)):
        x = np.array([it[n] for it in items], float)
        s = x.std() or 1.0
        z.append(sign * (x - x.mean()) / s)
    return np.sum(z, axis=0)


# ---- calibration on the docked pool ----
sc = json.load(open(W / "docking/gen_scores_qed.json"))
cal = {}
for r in sc:
    if r["score"] is None:
        continue
    d = desc(r["smiles"])
    if d is None:
        continue
    cal.setdefault(r["row"], []).append({**d, "vina": r["score"]})

X, y = [], []
for row, items in cal.items():
    c = composite(items)
    for ci, it in zip(c, items):
        X.append([ci])
        y.append(it["vina"])
X, y = np.array(X), np.array(y)
lin = LinearRegression().fit(X, y)
print(f"calibration: Vina ≈ {lin.intercept_:.3f} + {lin.coef_[0]:.3f} * composite  (n={len(y)})")
print(f"  corr: {np.corrcoef(X[:,0], y)[0,1]:.3f}")

pools = {
    "qed06_k16_s0.25 (docked, -7.857)": W / "testgen_qed/metrics_t0.0.json",
    "qed06_k16_s0.6": W / "testgen_qed2/metrics_t0.0.json",
    "qed075_k16_s0.6 (docking...)": W / "testgen_qed75/metrics_t0.0.json",
    "qed07_rings3_k8_s0.6": W / "testgen_rings/metrics_t0.0.json",
}
print(f"\n{'pool':>34} {'n_mol':>6} {'pred_vina':>10} {'rings':>7} {'HA':>6} {'qed':>7} {'logp':>6}")
for name, path in pools.items():
    if not path.exists():
        continue
    per = json.load(open(path))["matched"]["per_pocket"]
    preds, allc, rings, has, qeds, logps = [], [], [], [], [], []
    for row_s, v in per.items():
        smis = v.get("canon", [])
        items = [d for d in (desc(s) for s in smis) if d]
        if not items:
            continue
        c = composite(items)
        preds.extend((lin.intercept_ + lin.coef_[0] * c).tolist())
        allc.extend(c.tolist())
        rings.extend([it["rings"] for it in items])
        has.extend([it["HA"] for it in items])
        qeds.extend([it["qed"] for it in items])
        logps.extend([it["logp"] for it in items])
    print(f"{name:>34} {len(preds):>6} {np.mean(preds):>10.3f} {np.mean(rings):>7.2f} "
          f"{np.mean(has):>6.1f} {np.mean(qeds):>7.3f} {np.mean(logps):>6.2f}")

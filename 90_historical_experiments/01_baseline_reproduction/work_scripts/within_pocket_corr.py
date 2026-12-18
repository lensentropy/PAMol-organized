"""Within-pocket descriptor correlation + selection simulation.

Across-pocket correlation can be a size-matching artefact; what a selector needs is within-pocket
ranking ability. Then simulate per-pocket selection with the best descriptors and a composite.
"""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")
sc = json.load(open("/root/autodl-tmp/work/docking/gen_scores_qed.json"))
refs = json.load(open("/root/autodl-tmp/work/docking/reference_docking.json"))

by_pocket = {}
for r in sc:
    if r["score"] is None:
        continue
    m = Chem.MolFromSmiles(r["smiles"])
    if m is None:
        continue
    d = {
        "rings": rdMolDescriptors.CalcNumRings(m),
        "HA": m.GetNumHeavyAtoms(),
        "aromatic": rdMolDescriptors.CalcNumAromaticRings(m),
        "fsp3": rdMolDescriptors.CalcFractionCSP3(m),
        "HBD": rdMolDescriptors.CalcNumHBD(m),
        "logP": Descriptors.MolLogP(m),
    }
    by_pocket.setdefault(r["row"], []).append({"vina": r["score"], **d})

names = ["rings", "HA", "aromatic", "fsp3", "HBD", "logP"]
print(f"pockets {len(by_pocket)}")
for n in names:
    rs = []
    for row, items in by_pocket.items():
        v = [it["vina"] for it in items]
        x = [it[n] for it in items]
        if len(v) >= 10 and np.std(x) > 0:
            r, _ = spearmanr(x, v)
            if not np.isnan(r):
                rs.append(r)
    print(f"  within-pocket {n:>9}: mean spearman {np.mean(rs):+.3f} "
          f"(n={len(rs)} pockets, negative is better-binding for higher {n})")

# composite: standardize within pocket then average (rings+, HA+, aromatic+, fsp3-, HBD-)
def composite_scores(items):
    z = {}
    for n, sign in (("rings", 1), ("HA", 1), ("aromatic", 1), ("fsp3", -1), ("HBD", -1)):
        x = np.array([it[n] for it in items], dtype=float)
        s = x.std() or 1.0
        z[n] = sign * (x - x.mean()) / s
    return sum(z.values())


def selection_stats(k, scorer):
    kept, better = [], []
    for row, items in by_pocket.items():
        order = np.argsort(-scorer(items))[: (k or len(items))]
        v = np.array([it["vina"] for it in items])[order]
        kept.extend(v.tolist())
        ref = refs[str(row)]["ref_vina"]
        better.append(float(np.mean(v < ref)))
    return np.mean(kept), np.mean(better), len(kept)


print("\nselection by within-pocket composites:")
for label, scorer in (("composite", composite_scores),
                      ("rings only", lambda its: np.array([i["rings"] for i in its], float))):
    for k in (5, 10, 20, None):
        m, b, n = selection_stats(k, scorer)
        print(f"  {label:<10} top-{str(k):>4}: mean Vina {m:7.3f} | HighAff {b:.3f} | n {n}")

base = np.array([it["vina"] for its in by_pocket.values() for it in its])
print(f"\n  {'all (no select)':<10}          : mean Vina {base.mean():7.3f}")

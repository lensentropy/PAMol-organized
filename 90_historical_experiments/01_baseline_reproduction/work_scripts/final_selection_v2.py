"""Final selection table with the *validated* selector (rings + heavy atoms only).

The 5-term composite was partly fitted to the test pool: on 8 training pockets only rings
(rho -0.51) and HA (-0.32) replicate; fsp3 and HBD flip sign. So the honest selector uses rings+HA.
Compares: validated selector, the original 5-term one, and the oracle.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"
poses = json.load(open(DOCK / "gen_scores_125_rescored.json"))
refs = json.load(open(DOCK / "reference_docking_125.json"))
met = json.load(open(W / "testgen_qed75/metrics_t0.0.json"))["matched"]["per_pocket"]

score_by = {}
for p in poses:
    if p["score"] is not None:
        h = p["pose"].replace("_out.pdbqt", "")
        score_by.setdefault(str(p["row"]), {})[h] = p["score"]


def desc(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return {"rings": rdMolDescriptors.CalcNumRings(m), "HA": m.GetNumHeavyAtoms(),
            "aromatic": rdMolDescriptors.CalcNumAromaticRings(m),
            "fsp3": rdMolDescriptors.CalcFractionCSP3(m), "HBD": rdMolDescriptors.CalcNumHBD(m),
            "qed": QED.qed(m)}


pockets = []
for i_s, m in met.items():
    if i_s not in score_by:
        continue
    items, seen = [], set()
    for smi in m.get("canon", []):
        h = hashlib.md5(smi.encode()).hexdigest()[:12]
        if h in seen or h not in score_by[i_s]:
            continue
        seen.add(h)
        d = desc(smi)
        if d:
            items.append({**d, "vina": score_by[i_s][h]})
    if len(items) >= 3:
        pockets.append({"ref": refs[i_s]["ref_vina"], "items": items})


def z(items, name, sign=1):
    x = np.array([it[name] for it in items], float)
    return sign * (x - x.mean()) / (x.std() or 1.0)


def sel_comp2(items):
    return z(items, "rings") + z(items, "HA")


def sel_comp5(items):
    return z(items, "rings") + z(items, "HA") + z(items, "aromatic") - z(items, "fsp3") - z(items, "HBD")


def evaluate(scorer, k):
    vs, better, qed = [], [], []
    for p in pockets:
        items = p["items"]
        idx = list(range(len(items))) if (k is None or k >= len(items)) else list(np.argsort(-scorer(items))[:k])
        sel = [items[i] for i in idx]
        v = np.array([it["vina"] for it in sel])
        vs.extend(v.tolist())
        better.append(float(np.mean(v < p["ref"])))
        qed.extend([it["qed"] for it in sel])
    return float(np.mean(vs)), float(np.mean(better)), float(np.mean(qed)), len(vs)


print(f"pockets {len(pockets)} | molecules {sum(len(p['items']) for p in pockets)}")
print(f"{'selector':>10} {'k':>5} {'Vina':>8} {'HighAff':>8} {'QED':>7} {'n':>6}")
out = []
for name, scorer in (("comp2", sel_comp2), ("comp5", sel_comp5)):
    for k in (None, 20, 10, 5, 3):
        v, h, q, n = evaluate(scorer, k)
        out.append({"selector": name, "k": ("all" if k is None else k), "vina": v,
                    "high_aff": h, "qed": q, "n": n})
        print(f"{name:>10} {str(k):>5} {v:8.3f} {h:8.3f} {q:7.3f} {n:6d}")
json.dump(out, open(DOCK / "final_selection_validated.json", "w"), indent=1)

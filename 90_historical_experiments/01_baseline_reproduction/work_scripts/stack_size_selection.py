"""Stack the two improvements: size-conditioned pool + within-pocket descriptor selection.

Uses the already-docked size-conditioned molecules (<=8 per pocket) and asks whether selecting
the top-3 by the ring/size composite on top of size conditioning helps further.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"
GEN = DOCK / "gen"
refs = json.load(open(DOCK / "reference_docking.json"))
met = json.load(open(W / "testgen_size/metrics_t0.0.json"))["matched"]["per_pocket"]
pat = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")
LIMIT = 8


def desc(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return {"rings": rdMolDescriptors.CalcNumRings(m), "HA": m.GetNumHeavyAtoms(),
            "aromatic": rdMolDescriptors.CalcNumAromaticRings(m),
            "fsp3": rdMolDescriptors.CalcFractionCSP3(m), "HBD": rdMolDescriptors.CalcNumHBD(m),
            "qed": QED.qed(m)}


def composite(items):
    z = []
    for n, sign in (("rings", 1), ("HA", 1), ("aromatic", 1), ("fsp3", -1), ("HBD", -1)):
        x = np.array([it[n] for it in items], float)
        z.append(sign * (x - x.mean()) / (x.std() or 1.0))
    return np.sum(z, axis=0)


pockets = []
for i_s, rec in refs.items():
    i = int(i_s)
    d = GEN / f"{i:02d}_{rec['key']}"
    items, seen = [], set()
    for s in met.get(str(i), {}).get("canon", []):
        if s in seen:
            continue
        seen.add(s)
        if len(seen) > LIMIT:
            break
        f = d / f"{hashlib.md5(s.encode()).hexdigest()[:12]}_out.pdbqt"
        if not f.exists():
            continue
        m = pat.search(f.read_text(errors="replace"))
        de = desc(s)
        if not m or de is None:
            continue
        items.append({**de, "vina": float(m.group(1))})
    if len(items) >= 5:
        pockets.append((i, rec["ref_vina"], items))

print(f"pockets: {len(pockets)}")


def summarise(selector):
    d_all, ha_all, qed_all = [], [], []
    for i, rv, items in pockets:
        idx = selector(items)
        sel = [items[j] for j in idx]
        v = np.array([it["vina"] for it in sel])
        d_all.extend((v - rv).tolist())
        ha_all.append(float(np.mean(v < rv)))
        qed_all.extend([it["qed"] for it in sel])
    return np.mean(d_all), np.mean(ha_all), np.mean(qed_all), len(d_all)


for k in (3, 5, None):
    def sel(items, k=k):
        if k is None or k >= len(items):
            return list(range(len(items)))
        return list(np.argsort(-composite(items))[:k])
    d, ha, q, n = summarise(sel)
    label = f"size-cond {'all' if k is None else f'top-{k}(composite)'}"
    print(f"{label:>28}: dVina {d:+.3f} | HighAff {ha:.3f} | QED {q:.3f} | n {n}")

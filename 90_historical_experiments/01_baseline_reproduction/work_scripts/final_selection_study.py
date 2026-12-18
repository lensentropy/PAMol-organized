"""Final selection study on the best pool, under the Vina 1.2.5 protocol.

For k in {all, 20, 10, 5, 3, 2, 1} report mean Vina, High Affinity and QED for
  (a) descriptor selection  (ring/size composite, no docking needed, legal at generation time)
  (b) oracle selection      (ranked by measured Vina, upper bound only)
This is the last legal lever on High Affinity, and it also fixes how much of the paper's number
is reachable without docking in the loop.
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
    if p["score"] is None:
        continue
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
        if d is None:
            continue
        items.append({**d, "vina": score_by[i_s][h]})
    if len(items) >= 3:
        pockets.append({"row": int(i_s), "key": refs[i_s]["key"], "ref": refs[i_s]["ref_vina"],
                        "items": items})

print(f"pockets {len(pockets)} | molecules {sum(len(p['items']) for p in pockets)}")


def composite(items):
    z = []
    for n, sign in (("rings", 1), ("HA", 1), ("aromatic", 1), ("fsp3", -1), ("HBD", -1)):
        x = np.array([it[n] for it in items], float)
        z.append(sign * (x - x.mean()) / (x.std() or 1.0))
    return np.sum(z, axis=0)


def evaluate(mode, k):
    vs, better, qed, delta = [], [], [], []
    for p in pockets:
        items = p["items"]
        if k is None or k >= len(items):
            idx = list(range(len(items)))
        elif mode == "composite":
            idx = list(np.argsort(-composite(items))[:k])
        else:
            idx = list(np.argsort([it["vina"] for it in items])[:k])
        sel = [items[i] for i in idx]
        v = np.array([it["vina"] for it in sel])
        vs.extend(v.tolist())
        better.append(float(np.mean(v < p["ref"])))
        delta.append(float(np.mean(v)) - p["ref"])
        qed.extend([it["qed"] for it in sel])
    return dict(n=len(vs), vina=float(np.mean(vs)), high_aff=float(np.mean(better)),
                delta=float(np.mean(delta)), qed=float(np.mean(qed)))


rows = []
for mode in ("composite", "oracle"):
    for k in (None, 20, 10, 5, 3, 2, 1):
        r = evaluate(mode, k)
        r.update(mode=mode, k=("all" if k is None else k))
        rows.append(r)
        print(f"{mode:>9} k={str(k):>4}: Vina {r['vina']:7.3f} | HighAff {r['high_aff']:.3f} | "
              f"dVina {r['delta']:+.3f} | QED {r['qed']:.3f} | n {r['n']}", flush=True)

json.dump(rows, open(DOCK / "final_selection_study.json", "w"), indent=1)

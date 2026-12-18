"""Dev-side selection + docking for the frozen V3b configuration (k=15)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")


def z(items, key):
    a = np.array([x[key] if x.get(key) is not None else np.nan for x in items], float)
    m = ~np.isnan(a)
    out = np.zeros_like(a)
    if m.sum() > 1:
        out[m] = (a[m] - a[m].mean()) / (a[m].std() or 1.0)
    return out


def mmr(items, rel, k, lam):
    order = list(np.argsort(-rel))
    chosen = []
    while order and len(chosen) < k:
        best, bv = None, -1e9
        for j in order:
            red = max((DataStructs.TanimotoSimilarity(items[j]["fp"], items[c]["fp"]) for c in chosen),
                      default=0.0)
            v = (1 - lam) * rel[j] - lam * red
            if v > bv:
                bv, best = v, j
        chosen.append(best)
        order.remove(best)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(W / "v3/gen_dev_k15"))
    ap.add_argument("--dc", default=str(W / "v3/dev_k15_drugclip.json"))
    ap.add_argument("--stage", choices=["prefilter", "select"], required=True)
    args = ap.parse_args()

    d = Path(args.pool)
    ids = np.load(d / "pocket_index.npy")
    smis = json.load(open(d / "smiles.json"))
    by = defaultdict(list)
    for i, s in enumerate(smis):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        by[int(ids[i])].append({"smiles": s, "rings": rdMolDescriptors.CalcNumRings(m),
                                "ha": m.GetNumHeavyAtoms(), "qed": QED.qed(m),
                                "logp": Descriptors.MolLogP(m),
                                "fp": AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)})

    if args.stage == "prefilter":
        cand, pairs = [], []
        for row, items in by.items():
            rel = z(items, "rings") + z(items, "ha") + z(items, "qed")
            for j in mmr(items, rel, 10, 0.85):
                c = {k: items[j][k] for k in ("smiles", "rings", "ha", "qed", "logp")}
                c["row"] = row
                cand.append(c)
                pairs.append({"row": row, "key": str(row), "smiles": items[j]["smiles"]})
        (W / "v3/dev_k15_cand.json").write_text(json.dumps(cand, indent=1))
        (W / "v3/dev_k15_dc_pairs.json").write_text(json.dumps(pairs, indent=1))
        print(f"prefilter {len(cand)} candidates / {len(pairs)} DrugCLIP pairs")
        return

    dc = {r["smiles"]: r["score"] for r in json.loads(Path(args.dc).read_text())
          if r.get("score") is not None}
    cand = json.loads((W / "v3/dev_k15_cand.json").read_text())
    g = defaultdict(list)
    for c in cand:
        c["dc"] = dc.get(c["smiles"])
        m = Chem.MolFromSmiles(c["smiles"])
        if m is None:
            continue
        c["fp"] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        g[c["row"]].append(c)
    sel = []
    for row, items in g.items():
        rel = z(items, "rings") + z(items, "ha") + z(items, "qed") + z(items, "dc")
        for j in mmr(items, rel, 3, 0.3):
            s = items[j]
            sel.append({"row": row, "key": str(row), "smiles": s["smiles"],
                        "qed": s["qed"], "rings": s["rings"], "ha": s["ha"], "logp": s["logp"]})
    (W / "v3/dev_k15_pairs.json").write_text(json.dumps(sel, indent=1))
    print(f"selected {len(sel)} over {len(g)} pockets | QED "
          f"{np.mean([s['qed'] for s in sel]):.3f}")


if __name__ == "__main__":
    main()

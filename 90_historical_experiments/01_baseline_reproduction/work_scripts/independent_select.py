"""Frozen V2 pipeline applied to the independent test pockets.

stage prefilter : MMR(lambda=0.85) picks 10 per pocket  -> DrugCLIP pair list
stage select    : joint score + MMR(0.3) picks 3 per pocket -> final dock list
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
IND = W / "independent"


def load_pool(pool_dir):
    d = Path(pool_dir)
    ids = np.load(d / "pocket_index.npy")
    smis = json.load(open(d / "smiles.json"))
    keys = json.loads((IND / "manifest.json").read_text())
    by = defaultdict(list)
    for i, s in enumerate(smis):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        by[int(ids[i])].append({"smiles": s, "key": keys[int(ids[i])]["key"],
                                "rings": rdMolDescriptors.CalcNumRings(m),
                                "ha": m.GetNumHeavyAtoms(), "qed": QED.qed(m),
                                "logp": Descriptors.MolLogP(m),
                                "fp": AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)})
    return by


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
    ap.add_argument("--stage", choices=["prefilter", "select"], required=True)
    ap.add_argument("--pool", default=str(IND / "generated/k60"))
    ap.add_argument("--dc", default=str(IND / "drugclip.json"))
    ap.add_argument("--prefilter", type=int, default=10)
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    by = load_pool(args.pool)
    print(f"pockets {len(by)} | candidates {sum(len(v) for v in by.values())}")

    if args.stage == "prefilter":
        dc_pairs, cand = [], []
        for row, items in by.items():
            rel = z(items, "rings") + z(items, "ha") + z(items, "qed")
            for j in mmr(items, rel, args.prefilter, 0.85):
                c = {k: items[j][k] for k in ("smiles", "key", "rings", "ha", "qed", "logp")}
                c["row"] = row
                cand.append(c)
                dc_pairs.append({"row": row, "key": str(row), "smiles": items[j]["smiles"]})
        (IND / "cand.json").write_text(json.dumps(cand, indent=1))
        (IND / "dc_pairs.json").write_text(json.dumps(dc_pairs, indent=1))
        print(f"prefilter -> {len(cand)} candidates, {len(dc_pairs)} DrugCLIP pairs")
    else:
        cand = json.loads((IND / "cand.json").read_text())
        dc = {r["smiles"]: r["score"] for r in json.loads(Path(args.dc).read_text())
              if r.get("score") is not None}
        g = defaultdict(list)
        for c in cand:
            c["dc"] = dc.get(c["smiles"])
            m = Chem.MolFromSmiles(c["smiles"])
            if m is None:
                continue
            c["fp"] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            g[(c["row"], c["key"])].append(c)
        sel = []
        for (row, key), items in g.items():
            rel = z(items, "rings") + z(items, "ha") + z(items, "qed") + z(items, "dc")
            for j in mmr(items, rel, args.top, 0.3):
                s = items[j]
                sel.append({"row": row, "key": key, "smiles": s["smiles"],
                            "qed": s["qed"], "rings": s["rings"], "ha": s["ha"],
                            "logp": s["logp"], "dc": s["dc"]})
        (IND / "final_pairs.json").write_text(json.dumps(sel, indent=1))

        def div(smis):
            fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
                   for m in (Chem.MolFromSmiles(x) for x in smis) if m]
            if len(fps) < 2:
                return None
            s = [DataStructs.TanimotoSimilarity(fps[a], fps[b])
                 for a in range(len(fps)) for b in range(a + 1, len(fps))]
            return 1 - float(np.mean(s))
        gg = defaultdict(list)
        for s in sel:
            gg[s["key"]].append(s["smiles"])
        d = [div(v) for v in gg.values() if div(v)]
        print(f"selected {len(sel)} over {len(gg)} pockets | QED {np.mean([s['qed'] for s in sel]):.3f} "
              f"| div {np.mean(d):.3f} | LogP {np.mean([s['logp'] for s in sel]):.2f} "
              f"| HA {np.mean([s['ha'] for s in sel]):.1f}")


if __name__ == "__main__":
    main()

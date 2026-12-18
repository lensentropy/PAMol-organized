"""Final V2b selection: joint score + mild MMR over the diverse prefiltered candidates."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=str(W / "docking/v2b_pairs_raw.json"))
    ap.add_argument("--dc", default=str(W / "docking/v2b_drugclip.json"))
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--out", default=str(W / "docking/v2b_final_pairs.json"))
    args = ap.parse_args()

    cand = json.loads(Path(args.cand).read_text())
    dc = {r["smiles"]: r["score"] for r in json.loads(Path(args.dc).read_text())
          if r.get("score") is not None}
    by = defaultdict(list)
    for c in cand:
        m = Chem.MolFromSmiles(c["smiles"])
        if m is None:
            continue
        c["dc"] = dc.get(c["smiles"])
        c["fp"] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        by[c["row"]].append(c)

    sel = []
    for row, items in by.items():
        def z(key):
            a = np.array([x[key] if x.get(key) is not None else np.nan for x in items], float)
            m = ~np.isnan(a)
            out = np.zeros_like(a)
            if m.sum() > 1:
                out[m] = (a[m] - a[m].mean()) / (a[m].std() or 1.0)
            return out
        rel = z("rings") + z("ha") + z("qed") + z("dc")
        order = list(np.argsort(-rel))
        chosen = []
        while order and len(chosen) < args.top:
            best, bv = None, -1e9
            for j in order:
                red = max((DataStructs.TanimotoSimilarity(items[j]["fp"], items[c]["fp"]) for c in chosen),
                          default=0.0)
                v = (1 - args.lam) * rel[j] - args.lam * red
                if v > bv:
                    bv, best = v, j
            chosen.append(best)
            order.remove(best)
        for j in chosen:
            sel.append({"row": int(row), "key": items[j]["key"], "smiles": items[j]["smiles"],
                        "qed": items[j]["qed"], "rings": items[j]["rings"],
                        "ha": items[j]["ha"], "logp": items[j]["logp"], "dc": items[j]["dc"]})

    Path(args.out).write_text(json.dumps(sel, indent=1))

    def div(smis):
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
               for m in (Chem.MolFromSmiles(s) for s in smis) if m]
        if len(fps) < 2:
            return None
        sims = [DataStructs.TanimotoSimilarity(fps[a], fps[b])
                for a in range(len(fps)) for b in range(a + 1, len(fps))]
        return 1 - float(np.mean(sims))
    g = defaultdict(list)
    for s in sel:
        g[s["row"]].append(s["smiles"])
    d = [div(v) for v in g.values() if div(v)]
    print(f"selected {len(sel)} over {len(g)} pockets | QED {np.mean([s['qed'] for s in sel]):.3f} | "
          f"diversity {np.mean(d):.3f} | LogP {np.mean([s['logp'] for s in sel]):.2f} | "
          f"HA {np.mean([s['ha'] for s in sel]):.1f}")


if __name__ == "__main__":
    main()

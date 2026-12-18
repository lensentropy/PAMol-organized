"""V2 iteration: diversity-aware prefilter + MMR final selection.

The previous V2 run lost diversity at the descriptor prefilter (0.836 -> 0.672 -> 0.604), because
rings+HA+QED ranking concentrates on one scaffold type. This version
  1. prefilters with MMR (relevance minus redundancy) instead of plain top-K,
  2. scores those with DrugCLIP,
  3. picks the final 3 per pocket with MMR over the joint score.
Same generation and docking budget as before (141 dockings).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefilter", type=int, default=10)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.35)
    ap.add_argument("--out-cand", default=str(W / "docking/v2b_pairs_raw.json"))
    ap.add_argument("--out-dc-pairs", default=str(W / "docking/v2b_dc_pairs.json"))
    args = ap.parse_args()

    met = json.load(open(W / "testgen_qed75/metrics_t0.0.json"))["matched"]["per_pocket"]
    import csv
    rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))

    cand = []
    for i_s, m in met.items():
        i = int(i_s)
        key = rows[i]["pdb_path"].split("/")[0]
        seen, items = set(), []
        for s in m.get("canon", []):
            if not s or s in seen:
                continue
            seen.add(s)
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            items.append({"smiles": s, "rings": rdMolDescriptors.CalcNumRings(mol),
                          "ha": mol.GetNumHeavyAtoms(), "qed": QED.qed(mol),
                          "logp": Descriptors.MolLogP(mol),
                          "fp": AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)})
        if len(items) < args.prefilter:
            continue
        rs = np.array([x["rings"] for x in items], float)
        ha = np.array([x["ha"] for x in items], float)
        qs = np.array([x["qed"] for x in items], float)
        def z(a):
            return (a - a.mean()) / (a.std() or 1.0)
        rel = z(rs) + z(ha) + z(qs)

        # MMR prefilter
        order = list(np.argsort(-rel))
        chosen = []
        while order and len(chosen) < args.prefilter:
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
            cand.append({"row": i, "key": key, "smiles": items[j]["smiles"],
                         "rings": items[j]["rings"], "ha": items[j]["ha"],
                         "qed": items[j]["qed"], "logp": items[j]["logp"]})

    Path(args.out_cand).write_text(json.dumps(cand, indent=1))
    Path(args.out_dc_pairs).write_text(json.dumps(
        [{"row": c["row"], "key": str(c["row"]), "smiles": c["smiles"]} for c in cand], indent=1))

    by = defaultdict(list)
    for c in cand:
        by[c["row"]].append(c["smiles"])
    def div(smis):
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)
               for m in (Chem.MolFromSmiles(s) for s in smis) if m]
        if len(fps) < 2:
            return None
        sims = [DataStructs.TanimotoSimilarity(fps[a], fps[b])
                for a in range(len(fps)) for b in range(a + 1, len(fps))]
        return 1 - float(np.mean(sims))
    d = [div(v) for v in by.values() if div(v)]
    print(f"MMR prefilter: {len(cand)} candidates over {len(by)} pockets | "
          f"prefilter diversity {np.mean(d):.3f} (plain top-10 was 0.672)")


if __name__ == "__main__":
    main()

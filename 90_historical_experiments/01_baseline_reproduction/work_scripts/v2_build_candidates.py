"""V2 milestone: joint (descriptor + DrugCLIP) selection on the 47 official test pairs.

Pipeline
  1. descriptor prefilter: top-K per pocket by rings+HA+QED from the generation pool
     (this is free, no docking)
  2. DrugCLIP scoring only on those K per pocket (cheap, GPU)
  3. final ranking = z(rings)+z(HA)+z(QED)+z(DrugCLIP), take top-N per pocket
  4. dock only the selected molecules with qvina2.1 under the paper's protocol

The unfiltered generation distribution is already measured (-7.207 / 0.574), so this stage only adds
the selection numbers and their docking cost.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(W / "testgen_qed75"))
    ap.add_argument("--prefilter", type=int, default=10)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--out", default=str(W / "docking/v2_pairs_raw.json"))
    ap.add_argument("--pockets", default=str(W / "docking/v2_pockets.json"))
    args = ap.parse_args()

    met = json.load(open(Path(args.pool) / "metrics_t0.0.json"))["matched"]["per_pocket"]
    import csv
    rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))
    root = Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10")
    roots = [root,
             Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
             Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]

    cand, pockets = [], {}
    for i_s, m in met.items():
        i = int(i_s)
        rec = rows[i]
        key = rec["pdb_path"].split("/")[0]
        pockets[str(i)] = key
        seen, items = set(), []
        for s in m.get("canon", []):
            if not s or s in seen:
                continue
            seen.add(s)
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            items.append({"smiles": s,
                          "rings": rdMolDescriptors.CalcNumRings(mol),
                          "ha": mol.GetNumHeavyAtoms(),
                          "qed": QED.qed(mol)})
        if not items:
            continue
        rs = np.array([x["rings"] for x in items], float)
        ha = np.array([x["ha"] for x in items], float)
        qs = np.array([x["qed"] for x in items], float)
        def z(a):
            return (a - a.mean()) / (a.std() or 1.0)
        sc = z(rs) + z(ha) + z(qs)
        order = np.argsort(-sc)[: args.prefilter]
        for j in order:
            cand.append({"row": i, "key": key, "smiles": items[j]["smiles"],
                         "rings": items[j]["rings"], "ha": items[j]["ha"], "qed": items[j]["qed"]})

    Path(args.out).write_text(json.dumps(cand, indent=1))
    Path(args.pockets).write_text(json.dumps(pockets, indent=1))
    print(f"candidates for DrugCLIP: {len(cand)} over {len(pockets)} pockets")

    # descriptor-only ranking (fallback if DrugCLIP is unavailable for a pocket)
    by = {}
    for c in cand:
        by.setdefault(c["row"], []).append(c)
    print(f"per pocket: {np.mean([len(v) for v in by.values()]):.1f} candidates")


if __name__ == "__main__":
    main()

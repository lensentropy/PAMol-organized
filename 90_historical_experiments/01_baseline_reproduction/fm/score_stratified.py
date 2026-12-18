"""Size-stratified docking report.

Vina tracks ligand size with r = -0.78 in our own pools, and the 47 test reference ligands are
small (HA 16) while the training set averages HA 24. So a raw HighAff number mixes "this model
makes better molecules" with "this model makes bigger molecules". This script separates them:

  * overall    : mean Vina and P(gen < ref) over everything docked
  * by HA bin  : the same two numbers inside heavy-atom bins
  * size-matched: only molecules within +-2 heavy atoms of that pocket's reference ligand

    python score_stratified.py --pool pools/res_ot
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
PAT = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")
F = Path("/root/autodl-tmp/pamol_run_now/features")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--index", default="/root/autodl-tmp/work/fm/test47_index.json")
    ap.add_argument("--tol", type=int, default=2, help="heavy-atom tolerance for size matching")
    args = ap.parse_args()

    p = Path(args.pool)
    idx = json.loads(Path(args.index).read_text())
    smiles = json.loads((p / "smiles.json").read_text())
    ids = np.load(p / "pocket_index.npy")
    ha_test = np.load(F / "ha_test.npy")
    # pool rows are positions in the 47-pocket manifest, not staging rows
    man = json.loads(Path("/root/autodl-tmp/work/independent/manifest.json").read_text())
    row2ha = {str(i): float(ha_test[int(e["tape_row"])]) for i, e in enumerate(man)}

    rows = defaultdict(list)          # row -> [(ha, vina)]
    for i, s in enumerate(smiles):
        if not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        row = int(ids[i])
        h = hashlib.md5(s.encode()).hexdigest()[:12]
        f = p / f"p{row}" / f"{h}_out.pdbqt"
        if not f.exists():
            continue
        mm = PAT.search(f.read_text(errors="replace"))
        if not mm:
            continue
        rows[str(row)].append((m.GetNumHeavyAtoms(), float(mm.group(1))))

    flat = [(r, ha, v) for r, xs in rows.items() for ha, v in xs]
    print(f"pool={p.name}  molecules with poses={len(flat)}  pockets={len(rows)}")

    def summarize(items, label):
        if not items:
            print(f"  {label:16s} n=0")
            return None
        v = np.array([x[2] for x in items])
        better = []
        for r, ha, vv in items:
            ref = idx[r]["ref_vina"]
            better.append(vv < ref)
        out = {"n": len(items), "vina": round(float(v.mean()), 3),
               "high_aff": round(float(np.mean(better)), 4)}
        print(f"  {label:16s} n={out['n']:4d}  vina={out['vina']:+.2f}  high_aff={out['high_aff']:.3f}")
        return out

    res = {"pool": str(p), "overall": summarize(flat, "overall")}

    bins = [(0, 12), (12, 15), (15, 18), (18, 22), (22, 99)]
    res["by_ha"] = {f"{lo}-{hi}": summarize([x for x in flat if lo <= x[1] < hi], f"HA {lo}-{hi}")
                    for lo, hi in bins}

    matched = []
    for r, xs in rows.items():
        target = row2ha.get(r, 0.0)
        if target <= 0:
            continue
        matched += [(r, ha, v) for ha, v in xs if abs(ha - target) <= args.tol]
    res["size_matched"] = summarize(matched, "size-matched")

    ref_v = np.array([idx[r]["ref_vina"] for r in rows])
    ha_ref = np.array([row2ha[r] for r in rows if r in row2ha])
    print(f"  reference ligands: vina={ref_v.mean():+.2f}  HA median={np.median(ha_ref):.0f}")

    (p / "score_stratified.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()


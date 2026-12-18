"""Collect per-molecule docking scores from the cached pose files.

dock_dev_validate.py writes only pocket-level aggregates; the per-molecule scores are recoverable
from the cached poses (dev_eval/<pool>/p<row>/<md5>_out.pdbqt), which also means nothing is
re-docked.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
PAT = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")
# vina 1.2.x python API writes no REMARK line; fall back to the mode table
TAB = re.compile(r"^\s*(\d+)\s+(-?\d+\.\d+)\s+")


def score_of(p):
    best = None
    for line in p.read_text(errors="replace").splitlines():
        m = PAT.search(line)
        if m:
            v = float(m.group(1))
            best = v if best is None else min(best, v)
            continue
        m = TAB.match(line)
        if m:
            v = float(m.group(2))
            best = v if best is None else min(best, v)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default=str(W / "dev_eval/pool40"))
    ap.add_argument("--out", default=str(W / "dev_eval/pool40/dock_per_molecule.json"))
    args = ap.parse_args()

    pool = Path(args.pool_dir)
    ids = np.load(pool / "pocket_index.npy")
    smis = json.load(open(pool / "smiles.json"))

    per, miss = [], 0
    for i, s in enumerate(smis):
        if not s:
            continue
        row = int(ids[i])
        h = hashlib.md5(s.encode()).hexdigest()[:12]
        f = pool / f"p{row}" / f"{h}_out.pdbqt"
        if not f.exists():
            miss += 1
            continue
        v = score_of(f)
        if v is None:
            miss += 1
            continue
        per.append({"key": str(row), "smiles": s, "vina": v})
    out = {"per_ligand": per,
           "aggregate": {"n": len(per), "missing": miss,
                         "mean": round(float(np.mean([x["vina"] for x in per])), 3)}}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"collected {len(per)} scores, {miss} missing -> {args.out}")


if __name__ == "__main__":
    main()

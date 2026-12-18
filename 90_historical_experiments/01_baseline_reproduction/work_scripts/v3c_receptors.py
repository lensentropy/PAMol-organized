"""Build receptors and dock the surrogate training candidates (local Vina protocol)."""
import argparse
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
ROOTS = [Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10"),
         Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
         Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]


def build_one(job):
    n, key, rel, outdir = job
    d = Path(outdir) / f"p{n:02d}"
    d.mkdir(parents=True, exist_ok=True)
    pdb = next((r / rel for r in ROOTS if (r / rel).exists()), None)
    if pdb is None:
        return None
    stem = pdb.name.replace("_pocket10.pdb", "")
    sdf = next((c for c in (pdb.parent / f"{stem}.sdf", pdb.with_suffix(".sdf")) if c.exists()), None)
    if sdf is None:
        return None
    rec = d / "receptor.pdbqt"
    if not rec.exists():
        subprocess.run(["obabel", "-i", "pdb", str(pdb), "-o", "pdbqt", "-O", str(rec), "-xr"],
                       capture_output=True, text=True)
    if not rec.exists():
        return None
    m = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=False)
    if m is None:
        return None
    conf = m.GetConformer()
    xyz = np.array([[conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y, conf.GetAtomPosition(a).z]
                    for a in range(m.GetNumAtoms())])
    center = xyz.mean(0)
    size = np.maximum(xyz.max(0) - xyz.min(0) + 10.0, 20.0)
    return {"idx": n, "key": key, "receptor": str(rec),
            "box": [*[round(float(v), 3) for v in center], *[round(float(v), 1) for v in size]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(W / "surrogate_v3"))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    d = Path(args.dir)
    meta = json.loads((d / "meta.json").read_text())
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    jobs = [(i, p["key"], rows[p["row"]]["pdb_path"], str(d / "receptors"))
            for i, p in enumerate(meta["pockets"])]
    (d / "receptors").mkdir(parents=True, exist_ok=True)
    idx = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(build_one, jobs):
            if r:
                idx[str(r["idx"])] = r
    (d / "index.json").write_text(json.dumps(idx, indent=1))
    print(f"receptors ready: {len(idx)}/{len(jobs)}")


if __name__ == "__main__":
    main()

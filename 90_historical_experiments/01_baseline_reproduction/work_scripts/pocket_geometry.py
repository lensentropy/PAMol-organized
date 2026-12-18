"""Do raw pocket-geometry descriptors predict reference ligand size, and do they transfer?

Learned 768-d features overfit to the training pockets (CV rho 0.69 -> test 0.25). Here the
candidate signal is geometry only: atom/residue counts and the bounding box of the pocket crop.
Calibrated on a sample of training pockets, then checked on the 47 test pockets.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
ROOTS = [Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10"),
         Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
         Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]


def locate(rel):
    for root in ROOTS:
        p = root / rel
        if p.exists():
            return p
    return None


def geom(pdb):
    xs, ys, zs = [], [], []
    residues = set()
    with open(pdb, errors="replace") as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                try:
                    xs.append(float(line[30:38]))
                    ys.append(float(line[38:46]))
                    zs.append(float(line[46:54]))
                    residues.add(line[22:27])
                except ValueError:
                    continue
    if not xs:
        return None
    x, y, z = np.array(xs), np.array(ys), np.array(zs)
    ext = np.array([x.max() - x.min(), y.max() - y.min(), z.max() - z.min()])
    return {"n_atoms": len(xs), "n_res": len(residues), "extent": float(ext.max()),
            "bbox_vol": float(np.prod(ext + 1e-6)), "radius": float(np.mean(np.linalg.norm(
                np.stack([x - x.mean(), y - y.mean(), z - z.mean()], 1), axis=1)))}


def ha(smi):
    m = Chem.MolFromSmiles(smi)
    return m.GetNumHeavyAtoms() if m else None


# --- training sample ---
rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
by_pocket = {}
for r in rows:
    k = r["pdb_path"].split("/")[0]
    by_pocket.setdefault(k, r)
keys = sorted(by_pocket)
random.seed(0)
sample = random.sample(keys, min(300, len(keys)))
Xtr, ytr = [], []
for k in sample:
    p = locate(by_pocket[k]["pdb_path"])
    v = ha(by_pocket[k]["smiles"])
    if p is None or v is None:
        continue
    g = geom(p)
    if g is None:
        continue
    g["ref_ha"] = v
    Xtr.append(g)
print(f"train sample {len(Xtr)} pockets")

# --- test ---
rows_te = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))
Xte = []
for r in rows_te:
    p = locate(r["pdb_path"])
    v = ha(r["smiles"])
    if p is None or v is None:
        continue
    g = geom(p)
    if g is None:
        continue
    g["ref_ha"] = v
    Xte.append(g)
print(f"test {len(Xte)} pockets")

for name in ("n_atoms", "n_res", "extent", "bbox_vol", "radius"):
    a = np.array([g[name] for g in Xtr])
    b = np.array([g["ref_ha"] for g in Xtr])
    r1, p1 = spearmanr(a, b)
    a2 = np.array([g[name] for g in Xte])
    b2 = np.array([g["ref_ha"] for g in Xte])
    r2, p2 = spearmanr(a2, b2)
    # does it explain the residual difficulty too?
    print(f"{name:>9}: train rho {r1:+.3f} (p={p1:.1e}) | test rho {r2:+.3f} (p={p2:.1e})")

json.dump({"train": Xtr, "test": Xte}, open(W / "adapter_data/geometry.json", "w"), indent=1)

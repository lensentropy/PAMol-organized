"""Compare AutoDock Vina 1.1.2 (CLI, old protocol) with the Python 1.2.5 engine on the same inputs.

Uses the already prepared receptors and reference ligand pdbqt files from the 47-pocket run.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from vina import Vina

W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"
refs = json.load(open(DOCK / "reference_docking.json"))


def old_score(d):
    f = d / "reference_out.pdbqt"
    if not f.exists():
        return None
    for line in f.read_text(errors="replace").splitlines():
        if line.startswith("REMARK VINA RESULT"):
            return float(line.split()[3])
    return None


def new_score(d, box):
    rec = d / "receptor.pdbqt"
    lig = d / "reference.pdbqt"
    if not (rec.exists() and lig.exists()):
        return None
    try:
        v = Vina(sf_name="vina", cpu=1, seed=0, verbosity=0)
        v.set_receptor(str(rec))
        v.set_ligand_from_file(str(lig))
        cx, cy, cz, sx, sy, sz = box
        v.compute_vina_maps(center=[cx, cy, cz], box_size=[sx, sy, sz])
        v.dock(exhaustiveness=8, n_poses=1)
        return float(v.energies(n_poses=1)[0][0])
    except Exception as exc:  # noqa: BLE001
        print("  1.2.5 failed:", type(exc).__name__, str(exc)[:120])
        return None


rows = []
for i_s, rec in refs.items():
    i = int(i_s)
    if rec.get("status") != "ok" or not rec.get("box_size"):
        continue
    d = DOCK / f"{i:02d}_{rec['key']}"
    old = old_score(d)
    new = new_score(d, [*rec["box_center"], *rec["box_size"]])
    if old is None or new is None:
        continue
    rows.append((i, rec["key"], old, new))
    print(f"{i:>2} {rec['key'][:26]:<26} 1.1.2 {old:>7.2f} | 1.2.5 {new:>7.2f}")
    if len(rows) >= 8:
        break

if rows:
    o = np.array([r[2] for r in rows])
    n = np.array([r[3] for r in rows])
    print(f"\nn={len(rows)} | 1.1.2 mean {o.mean():.3f} | 1.2.5 mean {n.mean():.3f} | "
          f"mean diff {(n - o).mean():+.3f} | corr {np.corrcoef(o, n)[0,1]:.3f}")
    json.dump([{"row": r[0], "key": r[1], "v112": r[2], "v125": r[3]} for r in rows],
              open(DOCK / "engine_compare.json", "w"), indent=1)

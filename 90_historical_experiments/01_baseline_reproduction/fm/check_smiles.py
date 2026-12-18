"""Count how many SMILES in each undocked pool RDKit can actually parse."""
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

fm = Path(sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/work/fm")
for d in sorted((fm / "pools").iterdir()):
    if not d.is_dir() or (d / "dock.json").exists():
        continue
    p = d / "smiles.json"
    if not p.exists():
        continue
    smis = json.loads(p.read_text())
    if not smis:
        continue
    ok = bad = big = 0
    for s in smis:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            bad += 1
        elif m.GetNumHeavyAtoms() > 60:
            big += 1
        else:
            ok += 1
    print(f"{d.name:26s} n={len(smis):5d} ok={ok:5d} bad={bad:4d} big={big:3d}  sample={str(smis[0])[:50]}")

"""Is the ring/size composite overfitted to the test pockets?

The composite was derived from within-pocket correlations measured on the *test* docking pool.
Re-check it on the 105 molecules docked on TRAINING pockets (8 pockets) - an independent sample.
"""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
ROOT = W / "surrogate"

rows = []
for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    smf, mf = d / "smiles.json", d / "meta.json"
    if not (smf.exists() and mf.exists()):
        continue
    key = json.loads(mf.read_text())["key"]
    for s in json.loads(smf.read_text()):
        f = next(d.glob("*.sdf"), None)
        rows.append((key, s))

# rebuild scores from the surrogate dock json (written by dock_surrogate run, if present)
dj = ROOT / "surrogate_dock.json"
if dj.exists():
    recs = json.load(open(dj))
    pairs = [(r.get("key") or "", r["smiles"], r["vina"]) for r in recs if r.get("vina") is not None]
else:
    # fall back: parse the per-pocket out files produced by the md5-named run
    import hashlib
    import re
    pat = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")
    pairs = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        smf, mf = d / "smiles.json", d / "meta.json"
        if not (smf.exists() and mf.exists()):
            continue
        key = json.loads(mf.read_text())["key"]
        for s in json.loads(smf.read_text()):
            f = d / f"{hashlib.md5(s.encode()).hexdigest()[:12]}_out.pdbqt"
            if f.exists():
                m = pat.search(f.read_text(errors="replace"))
                if m:
                    pairs.append((key, s, float(m.group(1))))

print(f"training-pocket molecules: {len(pairs)} over {len({k for k, _, _ in pairs})} pockets")


def desc(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return {"rings": rdMolDescriptors.CalcNumRings(m), "HA": m.GetNumHeavyAtoms(),
            "aromatic": rdMolDescriptors.CalcNumAromaticRings(m),
            "fsp3": rdMolDescriptors.CalcFractionCSP3(m), "HBD": rdMolDescriptors.CalcNumHBD(m)}


by = {}
for k, s, v in pairs:
    d = desc(s)
    if d:
        by.setdefault(k, []).append({**d, "vina": v})

for name, sign in (("rings", 1), ("HA", 1), ("aromatic", 1), ("fsp3", -1), ("HBD", -1)):
    rs = []
    for k, items in by.items():
        if len(items) < 6:
            continue
        x = [sign * it[name] for it in items]
        y = [it["vina"] for it in items]
        if np.std(x) == 0:
            continue
        r, _ = spearmanr(x, y)
        if not np.isnan(r):
            rs.append(r)
    print(f"  within-pocket {name:>9}: mean spearman {np.mean(rs):+.3f} over {len(rs)} pockets "
          f"(negative = larger value binds better)")

# composite
def comp(items):
    z = []
    for n, sg in (("rings", 1), ("HA", 1), ("aromatic", 1), ("fsp3", -1), ("HBD", -1)):
        x = np.array([it[n] for it in items], float)
        z.append(sg * (x - x.mean()) / (x.std() or 1.0))
    return np.sum(z, 0)


rs = []
for k, items in by.items():
    if len(items) < 6:
        continue
    r, _ = spearmanr(comp(items), [it["vina"] for it in items])
    if not np.isnan(r):
        rs.append(r)
print(f"  composite                 : mean spearman {np.mean(rs):+.3f} over {len(rs)} training pockets")

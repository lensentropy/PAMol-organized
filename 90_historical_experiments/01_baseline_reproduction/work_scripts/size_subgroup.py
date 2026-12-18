"""Size conditioning by subgroup: does it only work where the size prediction is accurate?"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"
GEN = DOCK / "gen"
refs = json.load(open(DOCK / "reference_docking.json"))
met = json.load(open(W / "testgen_size/metrics_t0.0.json"))["matched"]["per_pocket"]
met_b = json.load(open(W / "testgen_qed/metrics_t0.0.json"))["matched"]["per_pocket"]
targets = json.load(open(W / "adapter_data/size_targets.json"))["targets"]
pat = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")
LIMIT = 8

BASE = {}
for r in json.load(open(DOCK / "gen_scores_qed.json")):
    if r["score"] is not None:
        BASE.setdefault(r["row"], {})[r["smiles"]] = r["score"]


def size_scores(i, canon):
    d = GEN / f"{i:02d}_{refs[str(i)]['key']}"
    out, seen = [], set()
    for s in canon:
        if s in seen:
            continue
        seen.add(s)
        if len(seen) > LIMIT:
            break
        f = d / f"{hashlib.md5(s.encode()).hexdigest()[:12]}_out.pdbqt"
        if f.exists():
            m = pat.search(f.read_text(errors="replace"))
            if m:
                out.append(float(m.group(1)))
    return out


def base_scores(i, canon):
    out, seen = [], set()
    for s in canon:
        if s in seen:
            continue
        seen.add(s)
        if len(seen) > LIMIT:
            break
        v = BASE.get(i, {}).get(s)
        if v is not None:
            out.append(v)
    return out


rows = []
for i_s, rec in refs.items():
    i = int(i_s)
    sz = size_scores(i, met.get(str(i), {}).get("canon", []))
    bs = base_scores(i, met_b.get(str(i), {}).get("canon", []))
    if len(sz) < 5 or len(bs) < 5:
        continue
    n = min(len(sz), len(bs))
    sz, bs = sz[:n], bs[:n]
    rv = rec["ref_vina"]
    t = targets[str(i)]
    rows.append({"row": i, "err": abs(t["pred_ha"] - t["true_ha"]), "true_ha": t["true_ha"],
                 "pred": t["pred_ha"],
                 "d_size": float(np.mean(sz)) - rv, "d_base": float(np.mean(bs)) - rv,
                 "v_size": float(np.mean(sz)), "v_base": float(np.mean(bs))})

print(f"pockets {len(rows)} | mean |pred-true| HA {np.mean([r['err'] for r in rows]):.2f}")
errs = np.array([r["err"] for r in rows])
med = np.median(errs)
for label, sel in (("accurate (|err| <= median)", [r for r in rows if r["err"] <= med]),
                   ("inaccurate (> median)", [r for r in rows if r["err"] > med])):
    ds = np.array([r["d_size"] for r in sel])
    db = np.array([r["d_base"] for r in sel])
    vs = np.array([r["v_size"] for r in sel])
    vb = np.array([r["v_base"] for r in sel])
    print(f"\n{label}: {len(sel)} pockets")
    print(f"  baseline : Vina {vb.mean():.3f} | dVina {db.mean():+.3f}")
    print(f"  size-cond: Vina {vs.mean():.3f} | dVina {ds.mean():+.3f}")
    print(f"  improvement {(db - ds).mean():+.3f} | better in {np.mean(ds < db) * 100:.0f}%")

# also stratify by reference size (where the mismatch was supposed to bite)
print("\nby reference ligand size:")
for lo, hi in ((0, 25), (26, 32), (33, 40), (41, 100)):
    sel = [r for r in rows if lo <= r["true_ha"] <= hi]
    if len(sel) < 4:
        continue
    ds = np.array([r["d_size"] for r in sel])
    db = np.array([r["d_base"] for r in sel])
    print(f"  HA {lo}-{hi}: n={len(sel):>2} baseline dVina {db.mean():+.3f} -> "
          f"size {ds.mean():+.3f} | improvement {(db - ds).mean():+.3f}")

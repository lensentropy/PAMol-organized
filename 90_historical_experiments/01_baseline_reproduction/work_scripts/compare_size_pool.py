"""Interim comparison: size-conditioned pool vs the unconditioned pool on the same pockets.

Both pools are docked with the same protocol; to keep the comparison fair we take the same number
of molecules per pocket from each (the size pool has up to 8, so we also cap the baseline at 8).
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"
GEN = DOCK / "gen"
refs = json.load(open(DOCK / "reference_docking.json"))
met_size = json.load(open(W / "testgen_size/metrics_t0.0.json"))["matched"]["per_pocket"]
met_base = json.load(open(W / "testgen_qed/metrics_t0.0.json"))["matched"]["per_pocket"]
pat = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")
LIMIT = 8


def scores_for(i, canon):
    d = GEN / f"{i:02d}_{refs[str(i)]['key']}"
    out = []
    seen = set()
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


# baseline scores come from the first docking run's JSON (its file names used a random hash, so
# they cannot be looked up by md5)
BASE = {}
for r in json.load(open(DOCK / "gen_scores_qed.json")):
    if r["score"] is not None:
        BASE.setdefault(r["row"], {})[r["smiles"]] = r["score"]


def baseline_for(i, canon):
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
    sz = scores_for(i, met_size.get(str(i), {}).get("canon", []))
    bs = baseline_for(i, met_base.get(str(i), {}).get("canon", []))
    if len(sz) < 5 or len(bs) < 5:
        continue
    n = min(len(sz), len(bs))
    sz, bs = sz[:n], bs[:n]
    rv = rec["ref_vina"]
    rows.append({"row": i, "key": rec["key"], "n": n, "ref": rv,
                 "size_vina": float(np.mean(sz)), "base_vina": float(np.mean(bs)),
                 "size_ha": float(np.mean(np.array(sz) < rv)),
                 "base_ha": float(np.mean(np.array(bs) < rv)),
                 "size_d": float(np.mean(sz)) - rv, "base_d": float(np.mean(bs)) - rv})

print(f"pockets comparable so far: {len(rows)}")
if rows:
    sv = np.array([r["size_vina"] for r in rows])
    bv = np.array([r["base_vina"] for r in rows])
    sd = np.array([r["size_d"] for r in rows])
    bd = np.array([r["base_d"] for r in rows])
    print(f"{'':>10} {'mean Vina':>10} {'mean dVina':>11} {'HighAff':>9} {'pockets better dVina':>21}")
    print(f"{'baseline':>10} {bv.mean():>10.3f} {bd.mean():>11.3f} "
          f"{np.mean([r['base_ha'] for r in rows]):>9.3f} {'':>21}")
    print(f"{'size-cond':>10} {sv.mean():>10.3f} {sd.mean():>11.3f} "
          f"{np.mean([r['size_ha'] for r in rows]):>9.3f} {np.mean(sd < bd) * 100:>20.0f}%")
    diff = sd - bd
    print(f"\ndVina improvement (baseline - size): mean {(-diff).mean():+.3f}, "
          f"positive in {(diff < 0).mean() * 100:.0f}% of {len(rows)} pockets")
    json.dump({"pockets": len(rows), "size_vina": float(sv.mean()), "base_vina": float(bv.mean()),
               "size_dvina": float(sd.mean()), "base_dvina": float(bd.mean()),
               "frac_improved": float((diff < 0).mean())},
              open(DOCK / "compare_size_vs_base.json", "w"), indent=1)

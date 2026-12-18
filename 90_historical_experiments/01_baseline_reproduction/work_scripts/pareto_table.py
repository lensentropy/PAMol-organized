"""Pareto table: QED vs binding for every pool, restricted to the pockets all of them cover.

Pools:
  A  QED>=0.6 prior        (testgen_qed)
  B  QED>=0.75 prior       (testgen_qed75)   -- only 31 pockets docked
  C  size-conditioned      (testgen_size)
All scores come from the same docking protocol; the pocket set is the intersection.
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
pat = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")
LIMIT = 8

pools = {
    "A QED>=0.6 (0.704)": ("testgen_qed", None),
    "B QED>=0.75 (0.805)": ("testgen_qed75", None),
    "C size-cond (0.745)": ("testgen_size", None),
}

# baseline A: scores from its JSON (old random file names); B/C: md5 lookup
A_JSON = {}
for r in json.load(open(DOCK / "gen_scores_qed.json")):
    if r["score"] is not None:
        A_JSON.setdefault(r["row"], {})[r["smiles"]] = r["score"]

scores = {"A QED>=0.6 (0.704)": {}, "B QED>=0.75 (0.805)": {}, "C size-cond (0.745)": {}}
qeds = {"A QED>=0.6 (0.704)": [], "B QED>=0.75 (0.805)": [], "C size-cond (0.745)": []}

for label, (pool, _) in pools.items():
    met = json.load(open(W / pool / "metrics_t0.0.json"))["matched"]["per_pocket"]
    for i_s, rec in refs.items():
        i = int(i_s)
        d = GEN / f"{i:02d}_{rec['key']}"
        seen = set()
        for s in met.get(str(i), {}).get("canon", []):
            if s in seen:
                continue
            seen.add(s)
            if len(seen) > LIMIT:
                break
            if label.startswith("A"):
                v = A_JSON.get(i, {}).get(s)
            else:
                f = d / f"{hashlib.md5(s.encode()).hexdigest()[:12]}_out.pdbqt"
                if not f.exists():
                    continue
                m = pat.search(f.read_text(errors="replace"))
                v = float(m.group(1)) if m else None
            if v is not None:
                scores[label].setdefault(i, []).append(v)

common = set(scores["A QED>=0.6 (0.704)"]) & set(scores["B QED>=0.75 (0.805)"]) & set(
    scores["C size-cond (0.745)"])
common = {i for i in common if min(len(scores[k][i]) for k in scores) >= 5}
print(f"pockets covered by all three pools with >=5 molecules: {len(common)}")

print(f"\n{'pool':>22} {'QED(pool)':>10} {'Vina':>8} {'dVina':>8} {'HighAff':>8} {'n':>6}")
for label in scores:
    vs, ds, ha, qs = [], [], [], []
    met = json.load(open(W / pools[label][0] / "metrics_t0.0.json"))["matched"]["per_pocket"]
    for i in sorted(common):
        n = min(len(scores[k][i]) for k in scores)          # equal budget per pocket
        v = np.array(scores[label][i][:n])
        rv = refs[str(i)]["ref_vina"]
        vs.extend(v.tolist())
        ds.extend((v - rv).tolist())
        ha.append(float(np.mean(v < rv)))
        qs.extend([met[str(i)].get("qed", 0)] * len(v))
    print(f"{label:>22} {np.mean([met[str(i)].get('qed', 0) for i in common]):>10.3f} "
          f"{np.mean(vs):>8.3f} {np.mean(ds):>+8.3f} {np.mean(ha):>8.3f} {len(vs):>6}")

json.dump({"pockets": sorted(common)}, open(DOCK / "pareto_pockets.json", "w"))

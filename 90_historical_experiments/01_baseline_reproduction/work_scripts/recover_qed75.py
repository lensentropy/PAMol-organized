"""Reconstruct the QED>=0.75 pool's docking results from the output files (md5-named), then score.

The docking run names outputs md5(smiles)[:12]_out.pdbqt, so the finished subset can be recovered
without waiting for the run to write its final JSON.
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
met = json.load(open(W / "testgen_qed75/metrics_t0.0.json"))["matched"]["per_pocket"]
pat = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")

rows, by_pocket = [], {}
for i_s, rec in refs.items():
    i = int(i_s)
    d = GEN / f"{i:02d}_{rec['key']}"
    if not d.exists():
        continue
    smis = met.get(str(i), {}).get("canon", [])
    seen = set()
    for s in smis:
        if s in seen:
            continue
        seen.add(s)
        if len(seen) > 30:
            break
        h = hashlib.md5(s.encode()).hexdigest()[:12]
        f = d / f"{h}_out.pdbqt"
        if not f.exists():
            continue
        m = pat.search(f.read_text(errors="replace"))
        if not m:
            continue
        v = float(m.group(1))
        rows.append({"row": i, "key": rec["key"], "smiles": s, "score": v})
        by_pocket.setdefault(i, []).append(v)

print(f"recovered {len(rows)} docked molecules across {len(by_pocket)} pockets")

sc = [(v - refs[str(i)]["ref_vina"]) for i, vs in by_pocket.items() for v in vs if refs[str(i)].get("ref_vina") is not None]
allv = np.array([r["score"] for r in rows])
print(f"mean Vina {allv.mean():.3f} | median {np.median(allv):.3f}")
better = []
for i, vs in by_pocket.items():
    rv = refs[str(i)].get("ref_vina")
    if rv is not None:
        better.append(float(np.mean(np.array(vs) < rv)))
print(f"HighAff (per-pocket refs) {np.mean(better):.3f} over {len(better)} pockets")
print(f"DeltaVina (mean gen - ref) {np.mean([np.mean(vs) - refs[str(i)]['ref_vina'] for i, vs in by_pocket.items()]):.3f}")

q = met
print(f"pool QED (decode) {np.mean([v['qed'] for v in q.values() if v.get('qed')]):.4f} | "
      f"diversity {np.mean([v['diversity'] for v in q.values() if v.get('diversity')]):.4f}")

(DOCK / "partial_qed75.json").write_text(json.dumps(rows, indent=1))

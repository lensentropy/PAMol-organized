"""High Affinity is defined against a reference baseline, so its value moves with the protocol.

This quantifies that sensitivity on the SAME generated molecules: the fraction better than
  (a) our per-pocket reference docking scores (mean -8.19),
  (b) the paper's reported test-set reference (-7.646 is PAMol's Vina; the paper's Ref.(Test) is -6.277),
  (c) a few fixed baselines in between.
"""
import json
from pathlib import Path

import numpy as np

D = Path("/root/autodl-tmp/work/docking")
scores = json.load(open(D / "gen_scores_qed.json"))
refs = json.load(open(D / "reference_docking.json"))

vals = [r["score"] for r in scores if r["score"] is not None]
per_pocket = {}
for r in scores:
    if r["score"] is not None:
        per_pocket.setdefault(r["row"], []).append(r["score"])

rows = {}
for label, base_fn in [
    ("per-pocket reference (ours, mean -8.19)", lambda i: refs[str(i)]["ref_vina"]),
    ("fixed -8.0", lambda i: -8.0),
    ("fixed -7.5", lambda i: -7.5),
    ("fixed -7.0", lambda i: -7.0),
    ("fixed -6.277 (paper Ref.Test)", lambda i: -6.277),
    ("fixed -6.0", lambda i: -6.0),
]:
    fr = []
    for i, sc in per_pocket.items():
        b = base_fn(i)
        if b is None:
            continue
        fr.append(np.mean([s < b for s in sc]))
    rows[label] = {"high_affinity": round(float(np.mean(fr)), 4), "pockets": len(fr)}

# pooled variant for the paper-style single number
for label, b in [("-8.19 pooled", -8.19), ("-6.277 pooled", -6.277)]:
    rows[label] = {"pooled_fraction": round(float(np.mean([s < b for s in vals])), 4)}

print(json.dumps(rows, indent=1))
(D / "high_affinity_sensitivity.json").write_text(json.dumps(rows, indent=1))
print("\nmolecules:", len(vals), "mean vina:", round(float(np.mean(vals)), 3))

"""Oracle analysis: how much of the High Affinity gap could be closed by a better selector?

Docking every molecule is the expensive part; this asks whether the *pool* already contains
molecules that beat the reference ligand. If it does, the bottleneck is selection, not generation.
Selection here is an oracle (uses Vina), so it is an upper bound, not a claim.
"""
import json
from pathlib import Path

import numpy as np

D = Path("/root/autodl-tmp/work/docking")
scores = json.load(open(D / "gen_scores_qed.json"))
refs = json.load(open(D / "reference_docking.json"))

by_pocket = {}
for r in scores:
    if r["score"] is not None:
        by_pocket.setdefault(r["row"], []).append(r["score"])

rows = []
for i, sc in sorted(by_pocket.items()):
    ref = refs[str(i)].get("ref_vina")
    sc = np.array(sc)
    rows.append({
        "row": i, "key": refs[str(i)]["key"], "n": len(sc), "ref": ref,
        "best": float(sc.min()), "mean": float(sc.mean()),
        "n_better": int((sc < ref).sum()) if ref is not None else 0,
        "frac_better": float((sc < ref).mean()) if ref is not None else None,
    })

n = len(rows)
has_winner = sum(1 for r in rows if r["n_better"] > 0)
print(f"pockets {n} | pockets with >=1 molecule better than reference: {has_winner} "
      f"({has_winner / n * 100:.1f}%)")

best_diff = np.array([r["best"] - r["ref"] for r in rows])
print(f"best-vs-reference: mean {best_diff.mean():.3f} kcal/mol, "
      f"better in {(best_diff < 0).mean() * 100:.1f}% of pockets")

# selection curves (oracle)
print("\noracle selection (per pocket, keep top-k by Vina):")
for k in (1, 3, 5, 10, 20, None):
    kept, better = [], []
    for r in rows:
        sc = np.sort(np.array(by_pocket[r["row"]]))[: (k or len(by_pocket[r["row"]]))]
        kept.extend(sc.tolist())
        if r["ref"] is not None:
            better.append(float(np.mean(sc < r["ref"])))
    print(f"  top-{str(k):>4}: mean Vina {np.mean(kept):7.3f} | HighAff {np.mean(better):.3f} "
          f"| molecules {len(kept)}")

# what fraction of pockets could be "won" with a per-pocket oracle of k
print("\nper-pocket success (mean Vina better than reference) by selection budget:")
for k in (1, 3, 5, 10):
    win = 0
    for r in rows:
        sc = np.sort(np.array(by_pocket[r["row"]]))[:k]
        if r["ref"] is not None and sc.mean() < r["ref"]:
            win += 1
    print(f"  top-{k}: {win}/{n} pockets")

summary = {"pockets": n, "pockets_with_winner": has_winner,
           "mean_best_minus_ref": float(best_diff.mean()),
           "frac_best_better": float((best_diff < 0).mean())}
(D / "oracle_selection.json").write_text(json.dumps(summary, indent=1))

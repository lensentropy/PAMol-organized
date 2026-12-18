"""Build a leakage-free development set for early stopping / model selection.

Constraints from the training protocol:
  * grouped split by protein pocket (all ligands of a pocket stay together),
  * must not overlap the official 47 test pockets,
  * must not be near-duplicates of them either (structure leakage), so pockets whose pocket
    feature is too similar to any official test pocket are excluded from dev,
  * the official test pockets are never touched again.

Output: work/dev_split/{dev_pockets.json, train_pairs.npy, dev_pairs.npy, report.json}
"""
import csv
import json
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
OUT = W / "dev_split"
OUT.mkdir(parents=True, exist_ok=True)

SIM_CUT = 0.50          # any dev pocket may share at most 0.50 cosine with an official test pocket
N_DEV = 100             # dev pockets (each ~40-50 ligands)


def main():
    train = np.load(W / "adapter_data/train.npz")
    test = np.load(W / "adapter_data/test.npz")
    feat_row = train["feat_row"]
    ptr = train["pocket"].astype(np.float32)
    pte = test["pocket"].astype(np.float32)

    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    keys = np.array([r["pdb_path"].split("/")[0] for r in rows])

    test_keys = {r["pdb_path"].split("/")[0]
                 for r in csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv"))}
    print(f"official train rows {len(rows)} | pockets {len(set(keys))} | test pockets {len(test_keys)}")

    # never allow an official test pocket into the pool (it is not in the train CSV, but check)
    assert not (set(keys) & test_keys), "official test pockets leaked into the training CSV"

    # structure-similarity screen against the official test pockets
    tn = ptr / (np.linalg.norm(ptr, axis=1, keepdims=True) + 1e-9)
    te = pte / (np.linalg.norm(pte, axis=1, keepdims=True) + 1e-9)
    sim = tn @ te.T
    max_sim = sim.max(1)                       # per training row

    # pocket-level: use the max over its ligands
    pocket_max_sim = {}
    for k, s in zip(keys, max_sim):
        if s > pocket_max_sim.get(k, -1):
            pocket_max_sim[k] = float(s)

    pockets = sorted(pocket_max_sim)
    safe = [k for k in pockets if pocket_max_sim[k] < SIM_CUT]
    removed = [k for k in pockets if pocket_max_sim[k] >= SIM_CUT]
    print(f"pockets excluded for structural proximity to test (cos >= {SIM_CUT}): {len(removed)}")
    print(f"  examples: {[(k, round(pocket_max_sim[k], 3)) for k in removed[:5]]}")
    print(f"pockets eligible for dev: {len(safe)}")

    rng = np.random.default_rng(0)
    dev_pockets = sorted(rng.choice(safe, size=min(N_DEV, len(safe)), replace=False).tolist())
    dev_set = set(dev_pockets)

    # one representative pair row per dev pocket (the models need indices, not names)
    first_row = {}
    for i, k in enumerate(keys):
        first_row.setdefault(k, i)
    dev_rows = [int(first_row[k]) for k in dev_pockets]

    is_dev = np.array([k in dev_set for k in keys])
    tr_idx = np.flatnonzero(~is_dev)
    dev_idx = np.flatnonzero(is_dev)
    print(f"train pairs {len(tr_idx)} | dev pairs {len(dev_idx)} over {len(dev_set)} pockets")

    # final leakage assertions
    assert not (dev_set & test_keys), "dev pocket overlaps official test"
    worst = max(pocket_max_sim[k] for k in dev_set)
    print(f"max structural similarity of any dev pocket to the official test set: {worst:.3f}")

    np.save(OUT / "train_pairs.npy", tr_idx)
    np.save(OUT / "dev_pairs.npy", dev_idx)
    json.dump({"dev_pockets": dev_pockets,
               "dev_rows": dev_rows,
               "excluded_similar": removed,
               "sim_cut": SIM_CUT,
               "n_train_pairs": int(len(tr_idx)),
               "n_dev_pairs": int(len(dev_idx)),
               "n_dev_pockets": len(dev_set),
               "max_dev_to_test_sim": worst,
               "official_test_pockets": sorted(test_keys)},
              open(OUT / "dev_split.json", "w"), indent=1)
    print("wrote", OUT / "dev_split.json")


if __name__ == "__main__":
    main()


"""Two checks needed before building the condition adapter.

1) Row join: official 53,268/47 split  ->  the 99,981/100-row feature caches
   (via basename of pdb_path + smiles). Without this no pocket feature exists for the official rows.
2) True condition-slot leverage: feed the frozen generator's 1024-d input directly
   (z || c512), bypassing the missing condition_MLE, and measure how much varying c moves the
   output direction (the earlier 0.98 cosine was confounded by the random MLE).
"""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

META = Path("/root/autodl-tmp/pamol_run_now/experiments/pamol_v7_fast/metadata")
OFF = Path(f"{REPO}/data")
OUT = Path("/root/autodl-tmp/work/adapter_prep")
OUT.mkdir(parents=True, exist_ok=True)


def base(p):
    return os.path.basename(p).strip()


def key(row):
    return (base(row["pdb_path"]), row["smiles"].strip())


def index_split(csv_path, cols):
    idx = {}
    dup = 0
    with open(csv_path, newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            k = key(r)
            if k in idx:
                dup += 1
            idx[k] = i
    return idx, dup


staging_train, dtr = index_split(META / "staging_train_grouped.csv", None)
staging_test, dte = index_split(META / "staging_test_grouped.csv", None)
off_train = list(csv.DictReader(open(OFF / "final_filtered_train.csv")))
off_test = list(csv.DictReader(open(OFF / "final_filtered_test.csv")))

train_map = [(i, staging_train.get(key(r))) for i, r in enumerate(off_train)]
test_map = [(i, staging_test.get(key(r))) for i, r in enumerate(off_test)]
n_tr = sum(1 for _, j in train_map if j is not None)
n_te = sum(1 for _, j in test_map if j is not None)
print(f"staging duplicates (train/test): {dtr}/{dte}")
print(f"official train rows matched: {n_tr}/{len(off_train)}")
print(f"official test  rows matched: {n_te}/{len(off_test)}")

# basename-only fallback for unmatched
if n_tr < len(off_train):
    st_base = {}
    with open(META / "staging_train_grouped.csv", newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            st_base.setdefault(base(r["pdb_path"]), i)
    n_tr2 = sum(1 for r in off_train if base(r["pdb_path"]) in st_base)
    print(f"  basename-only match: {n_tr2}/{len(off_train)}")

json.dump({"train_map": train_map, "test_map": test_map,
           "matched_train": n_tr, "matched_test": n_te},
          open(OUT / "row_join.json", "w"))

# ---- 2) condition-slot leverage, bypassing MLE ----
torch.manual_seed(0)
rng = np.random.default_rng(0)
g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth")
g.eval()
N = 128
z = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))
c = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))
c2 = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))
c_shift = c + torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32) * 0.1)
z2 = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))


def run(a, b):
    with torch.no_grad():
        return g.model(torch.cat([a, b], dim=1))


base_out = run(z, c)
out_cond = run(z, c2)
out_shift = run(z, c_shift)
out_z = run(z2, c)


def rel(x):
    return float((torch.linalg.norm(x - base_out, dim=1) / torch.linalg.norm(base_out, dim=1)).mean())


def cos(x):
    return float(torch.nn.functional.cosine_similarity(x, base_out, dim=1).mean())


stats = {
    "cond_slot_leverage": rel(out_cond),
    "cond_slot_local_leverage": rel(out_shift),
    "noise_leverage": rel(out_z),
    "cos_same_z_diff_cond": cos(out_cond),
    "cos_same_cond_diff_z": cos(out_z),
    "cond_share_of_variance": float((out_cond - base_out).pow(2).mean()
                                    / (base_out - base_out.mean(0, keepdim=True)).pow(2).mean()),
}
for k, v in stats.items():
    print(f"{k:>26}: {v:.4f}")
json.dump(stats, open(OUT / "cond_slot_leverage.json", "w"), indent=1)
print("wrote", OUT)

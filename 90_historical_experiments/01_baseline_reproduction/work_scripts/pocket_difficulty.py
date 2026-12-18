"""What predicts per-pocket difficulty on the 47 official test pockets?

For each pocket: mean generated Vina, reference Vina, ΔVina, generated valid rate, and a set of
pocket/ligand descriptors (residue count, sequence length, pocket feature norm, box volume,
reference ligand size, nearest-training-pocket similarity). Spearman across the 47 pockets.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

W = Path("/root/autodl-tmp/work")
sc = json.load(open(W / "docking/gen_scores_qed.json"))
refs = json.load(open(W / "docking/reference_docking.json"))
met = json.load(open(W / "testgen_qed/metrics_t0.0.json"))["matched"]["per_pocket"]
test = np.load(W / "adapter_data/test.npz")
rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))

by_pocket = {}
for r in sc:
    if r["score"] is not None:
        by_pocket.setdefault(r["row"], []).append(r["score"])

# nearest-training-pocket similarity (pocket feature cosine)
import torch

ck = torch.load(W / "cond_regressor/regressor.pt", map_location="cpu")
mu, sd = np.asarray(ck["mu"]), np.asarray(ck["sd"])
xtr = np.load(W / "adapter_data/train.npz")["pocket"].astype(np.float32)
xte = np.load(W / "adapter_data/test.npz")["pocket"].astype(np.float32)
tr = (xtr - mu) / sd
te = (xte - mu) / sd
trn = tr / (np.linalg.norm(tr, axis=1, keepdims=True) + 1e-9)
ten = te / (np.linalg.norm(te, axis=1, keepdims=True) + 1e-9)
sim = ten @ trn.T
nn_sim = sim.max(1)

feat = {"mean_vina": [], "ref_vina": [], "delta": [], "valid_rate": [], "nn_sim": [],
        "seq_len": [], "ref_ha": [], "box_vol": [], "n_scored": []}
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

for i, r in enumerate(rows):
    sc_i = by_pocket.get(i, [])
    if not sc_i:
        continue
    ref = refs[str(i)].get("ref_vina")
    m = met.get(str(i), {})
    mol = Chem.MolFromSmiles(r["smiles"])
    box = refs[str(i)].get("box_size") or [0, 0, 0]
    feat["mean_vina"].append(float(np.mean(sc_i)))
    feat["ref_vina"].append(ref if ref is not None else np.nan)
    feat["delta"].append(float(np.mean(sc_i)) - ref if ref is not None else np.nan)
    feat["valid_rate"].append(m.get("valid", 0) / max(m.get("n", 1), 1))
    feat["nn_sim"].append(float(nn_sim[i]))
    feat["seq_len"].append(len(r["pdb_sequence"]))
    feat["ref_ha"].append(mol.GetNumHeavyAtoms() if mol else np.nan)
    feat["box_vol"].append(float(np.prod(box)))
    feat["n_scored"].append(len(sc_i))

arr = {k: np.array(v, dtype=float) for k, v in feat.items()}
n = len(arr["mean_vina"])
print(f"pockets analysed: {n}")
print(f"mean_vina  mean {np.nanmean(arr['mean_vina']):.3f} sd {np.nanstd(arr['mean_vina']):.3f} "
      f"range [{np.nanmin(arr['mean_vina']):.2f}, {np.nanmax(arr['mean_vina']):.2f}]")
print(f"ref_vina   mean {np.nanmean(arr['ref_vina']):.3f} sd {np.nanstd(arr['ref_vina']):.3f}")
print(f"delta      mean {np.nanmean(arr['delta']):.3f}\n")

targets = ["ref_vina", "nn_sim", "seq_len", "ref_ha", "box_vol", "valid_rate"]
print(f"{'predictor':>12} {'rho(mean_vina)':>15} {'p':>10} {'rho(delta)':>12} {'p':>10}")
for t in targets:
    x = arr[t]
    ok = np.isfinite(x) & np.isfinite(arr["mean_vina"])
    r1, p1 = spearmanr(x[ok], arr["mean_vina"][ok])
    ok2 = np.isfinite(x) & np.isfinite(arr["delta"])
    r2, p2 = spearmanr(x[ok2], arr["delta"][ok2])
    print(f"{t:>12} {r1:>15.3f} {p1:>10.2e} {r2:>12.3f} {p2:>10.2e}")

json.dump({k: v.tolist() for k, v in arr.items()},
          open(W / "docking/pocket_difficulty.json", "w"), indent=1)

"""Are the retrieved conditions bad, or are the neighbours themselves polar ligands?

Recompute the nearest-pocket retrieval, then report (a) which pockets were picked, (b) the
properties of those training ligands themselves, compared with the generated molecules.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED

RDLogger.DisableLog("rdApp.*")
AD = Path("/root/autodl-tmp/work/adapter_data")
REG = Path("/root/autodl-tmp/work/cond_regressor")
INV = Path("/root/autodl-tmp/work/inversion")
OUT = Path("/root/autodl-tmp/work/retrieval_diag")
OUT.mkdir(parents=True, exist_ok=True)

import torch

ck = torch.load(REG / "regressor.pt", map_location="cpu")
mu, sd = np.asarray(ck["mu"]), np.asarray(ck["sd"])

train = np.load(AD / "train.npz")
test = np.load(AD / "test.npz")
xtr = (train["pocket"].astype(np.float32) - mu) / sd
xte = (test["pocket"].astype(np.float32) - mu) / sd
c_star = np.load(INV / "c_star_train.npy", mmap_mode="r")
err = np.load(INV / "c_star_train_err.npy")
rows = list(csv.DictReader(open("/root/autodl-tmp/work/official_space/train_rows.csv")))
keys = [r["pdb_path"].split("/")[0] for r in rows]
smiles = [r["smiles"] for r in rows]

xtr_n = xtr / (np.linalg.norm(xtr, axis=1, keepdims=True) + 1e-9)
xte_n = xte / (np.linalg.norm(xte, axis=1, keepdims=True) + 1e-9)
sim = xte_n @ xtr_n.T

picked, all_chosen = [], []
for i in range(len(xte)):
    order = np.argsort(-sim[i])
    seen, chosen = set(), []
    for j in order:
        if keys[j] in seen:
            continue
        seen.add(keys[j])
        chosen.append(int(j))
        if len(chosen) == 8:
            break
    picked.append((float(sim[i, chosen[0]]), keys[chosen[0]]))
    all_chosen.extend(chosen)

all_chosen = np.array(all_chosen)
print("top1 similarity: mean %.3f min %.3f max %.3f" % (
    np.mean([p[0] for p in picked]), min(p[0] for p in picked), max(p[0] for p in picked)))
cnt = Counter(keys[j] for j in all_chosen)
print("distinct pockets retrieved:", len(cnt), "| most common:", cnt.most_common(5))
print("inversion error of chosen rows: mean %.4f p95 %.4f" % (
    err[all_chosen].mean(), np.quantile(err[all_chosen], 0.95)))

mols = [m for m in (Chem.MolFromSmiles(smiles[j]) for j in all_chosen) if m is not None]
ref = {"n": len(mols),
       "qed": round(float(np.mean([QED.qed(m) for m in mols])), 4),
       "logp": round(float(np.mean([Descriptors.MolLogP(m) for m in mols])), 3),
       "ha": float(np.median([m.GetNumHeavyAtoms() for m in mols]))}
print("retrieved reference ligands:", ref)

# and for random rows, as a control
rng = np.random.default_rng(0)
rand = rng.choice(len(rows), 376, replace=False)
mols_r = [m for m in (Chem.MolFromSmiles(smiles[j]) for j in rand) if m is not None]
print("random control ligands:", {
    "n": len(mols_r),
    "qed": round(float(np.mean([QED.qed(m) for m in mols_r])), 4),
    "logp": round(float(np.mean([Descriptors.MolLogP(m) for m in mols_r])), 3),
    "ha": float(np.median([m.GetNumHeavyAtoms() for m in mols_r]))})

(OUT / "summary.json").write_text(str({"picked": picked[:10], "ref": ref, "distinct": len(cnt)}))
print("first 10 picks:", picked[:10])

"""Can the pocket feature vector predict the size of the ligand that belongs there?

If yes, generation can be size-conditioned without ever looking at the test reference ligand:
predict the expected heavy-atom count from the pocket, then borrow conditions only from training
ligands of that size.
"""
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")

train = np.load(W / "adapter_data/train.npz")
test = np.load(W / "adapter_data/test.npz")
xtr_all = train["pocket"].astype(np.float32)
xte_all = test["pocket"].astype(np.float32)

rows_tr = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
rows_te = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))


def ha(smi):
    m = Chem.MolFromSmiles(smi)
    return m.GetNumHeavyAtoms() if m else None


ytr = np.array([ha(r["smiles"]) if ha(r["smiles"]) else np.nan for r in rows_tr], dtype=float)
yte = np.array([ha(r["smiles"]) if ha(r["smiles"]) else np.nan for r in rows_te], dtype=float)
keys = np.array([r["pdb_path"].split("/")[0] for r in rows_tr])

ok = np.isfinite(ytr)
mu, sd = xtr_all[ok].mean(0), xtr_all[ok].std(0) + 1e-6
X = (xtr_all - mu) / sd
Xt = (xte_all - mu) / sd

print(f"train {len(ytr)} rows, {len(set(keys))} pockets | ref HA mean {np.nanmean(ytr):.1f} "
      f"sd {np.nanstd(ytr):.1f}")

# pocket-grouped CV
uniq = sorted(set(keys[ok]))
rng = np.random.default_rng(0)
val_groups = set(rng.choice(uniq, size=max(1, int(0.1 * len(uniq))), replace=False).tolist())
is_val = np.array([k in val_groups for k in keys])
tr_idx = ok & ~is_val
va_idx = ok & is_val

model = Ridge(alpha=10.0).fit(X[tr_idx], ytr[tr_idx])
pred_va = model.predict(X[va_idx])
rho_cv, p_cv = spearmanr(pred_va, ytr[va_idx])
print(f"grouped CV: Spearman(pred HA, true HA) = {rho_cv:.3f} (p={p_cv:.1e}), "
      f"MAE {np.mean(np.abs(pred_va - ytr[va_idx])):.2f}")

model_full = Ridge(alpha=10.0).fit(X[ok], ytr[ok])
pred_te = model_full.predict(Xt)
rho_te, p_te = spearmanr(pred_te, yte)
print(f"TEST: Spearman(pred HA, true HA) = {rho_te:.3f} (p={p_te:.2e}), "
      f"MAE {np.mean(np.abs(pred_te - yte)):.2f} over {len(yte)} pockets")
print(f"  predicted mean {pred_te.mean():.1f} vs true mean {yte.mean():.1f}")

np.save(W / "adapter_data/pred_ha_test.npy", pred_te)
json.dump({"cv_spearman": float(rho_cv), "test_spearman": float(rho_te),
           "test_mae": float(np.mean(np.abs(pred_te - yte))),
           "n_train": int(ok.sum()), "n_test": int(len(yte))},
          open(W / "adapter_data/size_predictor.json", "w"), indent=1)

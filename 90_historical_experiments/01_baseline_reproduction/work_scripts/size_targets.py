"""Calibrate expected ligand size from the pocket crop extent and emit per-test-pocket targets."""
import csv
import json
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
geo = json.load(open(W / "adapter_data/geometry.json"))
tr = geo["train"]
te = geo["test"]

x = np.array([g["extent"] for g in tr])
y = np.array([g["ref_ha"] for g in tr])
A = np.vstack([x, np.ones_like(x)]).T
slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
resid = y - (slope * x + intercept)
sd = float(resid.std())
print(f"calibration: HA ≈ {intercept:.2f} + {slope:.3f} * extent | residual sd {sd:.2f}")

rows_te = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))
targets = {}
for i, g in enumerate(te):
    pred = intercept + slope * g["extent"]
    targets[i] = {"pred_ha": round(float(pred), 2), "true_ha": int(g["ref_ha"]),
                  "extent": round(g["extent"], 2)}
preds = np.array([v["pred_ha"] for v in targets.values()])
trues = np.array([v["true_ha"] for v in targets.values()])
from scipy.stats import spearmanr
rho, p = spearmanr(preds, trues)
print(f"test: Spearman(pred, true) = {rho:.3f} (p={p:.2e}); pred mean {preds.mean():.1f} "
      f"vs true {trues.mean():.1f}; MAE {np.mean(np.abs(preds - trues)):.2f}")
json.dump({"slope": float(slope), "intercept": float(intercept), "targets": targets},
          open(W / "adapter_data/size_targets.json", "w"), indent=1)
print("wrote size_targets.json")

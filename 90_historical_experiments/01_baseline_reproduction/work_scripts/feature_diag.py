"""Is the pocket representation itself discriminative?

If two pockets' feature vectors are nearly parallel, no adapter can produce pocket-specific
conditions. Compare, across the 47 official test pockets:
  * raw HGNN-MCF features (768) and their standardized version
  * ProteinBERT sequence features (768)
  * the adapter's predicted conditions
  * the inversion targets c* (per ligand) within vs across pockets
"""
import json
from pathlib import Path

import numpy as np

FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
AD = Path("/root/autodl-tmp/work/adapter_data")
INV = Path("/root/autodl-tmp/work/inversion")
OUT = Path("/root/autodl-tmp/work/feature_diag")
OUT.mkdir(parents=True, exist_ok=True)


def pair_cos(x, n=47):
    x = np.asarray(x[:n], dtype=np.float64)
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    s = xn @ xn.T
    iu = np.triu_indices(len(x), 1)
    off = s[iu]
    return {"mean_offdiag": round(float(off.mean()), 4),
            "median_offdiag": round(float(np.median(off)), 4),
            "p05": round(float(np.quantile(off, 0.05)), 4),
            "p95": round(float(np.quantile(off, 0.95)), 4),
            "min": round(float(off.min()), 4)}


res = {}
data = np.load(AD / "test.npz")
res["hgnn_mcf_table"] = pair_cos(data["pocket"], len(data["pocket"]))
pb = np.load(FEAT / "proteinbert_test_768.npy")
res["proteinbert_test"] = pair_cos(pb, len(pb))

# standardized version (what the regressor sees)
st = (data["pocket"] - data["pocket"].mean(0)) / (data["pocket"].std(0) + 1e-6)
res["hgnn_mcf_standardized"] = pair_cos(st, len(st))

cond = np.load(Path("/root/autodl-tmp/work/testgen/conditions_matched.npy"))
res["predicted_conditions"] = pair_cos(cond, len(cond))

# c* targets: within-pocket vs across-pocket cosine (sample)
c_star = np.load(INV / "c_star_train.npy", mmap_mode="r")
c = np.asarray(c_star[:2000], dtype=np.float64)
cn = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12)
s = cn @ cn.T
iu = np.triu_indices(len(c), 1)
res["c_star_sample_pairs"] = {"mean_offdiag": round(float(s[iu].mean()), 4),
                              "median": round(float(np.median(s[iu])), 4)}

# variance share: how much of the pocket feature variance is a shared mean direction?
p = np.asarray(data["pocket"], dtype=np.float64)
mu = p.mean(0)
res["hgnn_mcf_shared_direction_share"] = round(float(np.linalg.norm(mu) ** 2 / (np.linalg.norm(p, axis=1) ** 2).mean()), 4)

for k, v in res.items():
    print(f"{k:>32}: {v}")
(OUT / "summary.json").write_text(json.dumps(res, indent=1))

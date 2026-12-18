"""Diagnose the collapse: how do generated latents differ from real ligand latents?

Compares mean / std / norm / covariance trace and the per-pair distance to the DDC manifold
proxy (nearest real latent distance). Also checks whether the condition itself is degenerate
(all pockets map to nearly the same vector).
"""
import json
import sys
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
d = Path(sys.argv[1]) if len(sys.argv) > 1 else W / "dev_val/e0015"
gen = np.load(d / "latents.npy")
ids = np.load(d / "pocket_index.npy")
gen = gen.reshape(len(gen), -1)
real = np.load(W / "dev_split/dev_quick_real_latents.npy").reshape(-1, 512)

print(f"generated {gen.shape} | real {real.shape}")
for name, x in (("gen", gen), ("real", real)):
    print(f"{name:>5}: mean_norm {np.linalg.norm(x, axis=1).mean():7.2f} | "
          f"abs_mean {np.abs(x).mean():.3f} | std {x.std():.3f} | "
          f"cov_trace {np.trace(np.cov(x.T)):8.2f} | zero_frac {(x==0).mean():.3f}")

# distance from each generated latent to the nearest real latent (manifold proximity proxy)
if len(real) > 0:
    rn = real / (np.linalg.norm(real, axis=1, keepdims=True) + 1e-9)
    gn = gen / (np.linalg.norm(gen, axis=1, keepdims=True) + 1e-9)
    sim = gn @ rn.T
    print(f"cos(gen, nearest real): mean {sim.max(1).mean():.3f} | "
          f"cos(gen, random real): {sim.mean():.3f}")

# condition degeneracy: are all pockets mapped to the same condition?
conds_path = W / "dev_val" / "conditions.npy"
if conds_path.exists():
    c = np.load(conds_path)
    cn = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
    s = cn @ cn.T
    iu = np.triu_indices(len(c), 1)
    print(f"condition pairwise cosine: mean {s[iu].mean():.3f} (1.0 = fully degenerate)")
else:
    print("no conditions.npy saved; add it in the next validation to measure condition collapse")

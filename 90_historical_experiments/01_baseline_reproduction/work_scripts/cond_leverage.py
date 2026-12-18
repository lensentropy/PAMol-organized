"""How much leverage does the condition have over the frozen official generator?

Paper Table 1 claims only 0.018 kcal/mol Vina difference between sequence-only and full fusion,
so the conditioning path may be intrinsically weak. Before training a condition adapter we
measure, with G frozen:
   * noise leverage : ||G(z1,c) - G(z2,c)|| / ||G(z,c)||   (varying z, same c)
   * cond  leverage : ||G(z,c1) - G(z,c2)|| / ||G(z,c)||   (varying c, same z)
and the cosine similarity of outputs produced from different conditions with identical z.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

OUT = Path("/root/autodl-tmp/work/cond_leverage")
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
rng = np.random.default_rng(0)
N = 128

g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth")
g.eval()

z = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))
z_other = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))
c = torch.from_numpy(rng.standard_normal((N, 768)).astype(np.float32) * 0.1)
c_other = torch.from_numpy(rng.standard_normal((N, 768)).astype(np.float32) * 0.1)
c_shift = c + torch.from_numpy(rng.standard_normal((N, 768)).astype(np.float32) * 0.1)

with torch.no_grad():
    base = g(z, c)
    zn = g(z_other, c)
    cn = g(z, c_other)
    cs = g(z, c_shift)

def rel(a, b):
    return float((torch.linalg.norm(a - b, dim=1) / torch.linalg.norm(base, dim=1)).mean())

def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=1).mean())

stats = {
    "noise_leverage": rel(base, zn),
    "cond_leverage": rel(base, cn),
    "cond_local_leverage": rel(base, cs),
    "cos_same_z_diff_cond": cos(base, cn),
    "cos_same_cond_diff_z": cos(base, zn),
    "latent_norm": float(torch.linalg.norm(base, dim=1).mean()),
}
for k, v in stats.items():
    print(f"{k:>24}: {v:.4f}")

# how much of the output variance is explained by the condition?
with torch.no_grad():
    inter = (cn - base).pow(2).mean()
    total = (base - base.mean(0, keepdim=True)).pow(2).mean()
print(f"{'cond_variance_share':>24}: {float(inter/total):.4f}")

(OUT / "stats.json").write_text(json.dumps(stats, indent=1))
print("wrote", OUT / "stats.json")

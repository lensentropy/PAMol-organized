"""Condition-leverage sanity check across condition magnitudes.

The earlier probe used |c| ~ 22.6 (512-dim N(0,1)), which is out of distribution for Fp. Here we
sweep |c| in {0.3, 1, 3, 10, 22.6} to see whether the "z barely matters" conclusion survives a
realistic condition scale, and where diversity would have to come from.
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
g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth")
g.eval()
N = 128
rng = np.random.default_rng(0)


def probe(scale):
    torch.manual_seed(0)
    z = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))
    z2 = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))
    c = torch.from_numpy((rng.standard_normal((N, 512)) * scale).astype(np.float32))
    c2 = torch.from_numpy((rng.standard_normal((N, 512)) * scale).astype(np.float32))
    c3 = c + torch.from_numpy((rng.standard_normal((N, 512)) * scale * 0.5).astype(np.float32))
    with torch.no_grad():
        base = g.model(torch.cat([z, c], 1))
        dz = g.model(torch.cat([z2, c], 1))
        dc = g.model(torch.cat([z, c2], 1))
        dloc = g.model(torch.cat([z, c3], 1))
    rel = lambda x: float((torch.linalg.norm(x - base, dim=1) / torch.linalg.norm(base, dim=1)).mean())
    cos = lambda x: float(torch.nn.functional.cosine_similarity(x, base, dim=1).mean())
    return dict(
        cond_scale=round(scale, 2),
        cond_norm=round(float(torch.linalg.norm(c, dim=1).mean()), 2),
        z_leverage=round(rel(dz), 4), c_leverage=round(rel(dc), 4),
        c_local=round(rel(dloc), 4),
        cos_z=round(cos(dz), 4), cos_c=round(cos(dc), 4),
        cond_var_share=round(float((dc - base).pow(2).mean()
                                   / (base - base.mean(0, keepdim=True)).pow(2).mean()), 4),
    )


rows = [probe(s) for s in (0.3, 1.0, 3.0, 10.0, 22.6)]
print(f"{'|c|':>6} {'c_norm':>7} {'z_lev':>6} {'c_lev':>6} {'c_loc':>6} {'cos_z':>6} {'cos_c':>6} {'share':>7}")
for r in rows:
    print(f"{r['cond_scale']:>6} {r['cond_norm']:>7} {r['z_leverage']:>6} {r['c_leverage']:>6} "
          f"{r['c_local']:>6} {r['cos_z']:>6} {r['cos_c']:>6} {r['cond_var_share']:>7}")
(OUT / "leverage_scale_sweep.json").write_text(json.dumps(rows, indent=1))
print("wrote", OUT / "leverage_scale_sweep.json")

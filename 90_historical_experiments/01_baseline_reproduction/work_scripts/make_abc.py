"""Stage 1 (torch): materialise the comparison latent sets as .npy for the TF decoder."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

OUT = Path("/root/autodl-tmp/work/abc")
OUT.mkdir(parents=True, exist_ok=True)
g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth").cuda().eval()
c_star = np.load("/root/autodl-tmp/work/inversion/c_star_train.npy", mmap_mode="r")
rng = np.random.default_rng(0)

sets = {}
idx = rng.choice(len(c_star), 256, replace=False)
sets["A_random_cstar_z0"] = (np.asarray(c_star[idx], dtype=np.float32), 0.0)
sets["A_random_cstar_z1"] = (np.asarray(c_star[idx], dtype=np.float32), 1.0)

conds = np.load("/root/autodl-tmp/work/testgen_retrieval/retrieval/conditions.npy").reshape(-1, 512)
sets["C_test_conditions_z0"] = (conds[: 47 * 8].astype(np.float32), 0.0)
sets["C_test_conditions_z1"] = (conds[: 47 * 8].astype(np.float32), 1.0)

info = {}
with torch.no_grad():
    for name, (c, sigma) in sets.items():
        ct = torch.from_numpy(c).cuda()
        z = torch.randn(len(c), 512, device="cuda") * sigma
        lat = g.model(torch.cat([z, ct], 1)).cpu().numpy()
        np.save(OUT / f"{name}.npy", lat)
        info[name] = {"n": len(lat), "sigma": sigma,
                      "norm_mean": float(np.linalg.norm(lat, axis=1).mean())}
        print(name, info[name], flush=True)
(OUT / "info.json").write_text(json.dumps(info, indent=1))

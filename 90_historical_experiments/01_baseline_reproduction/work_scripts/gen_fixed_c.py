"""Does z create diversity when the condition is fixed (one pocket = one condition)?

A trained adapter will emit a single c per pocket. If fixed-c sampling collapses to near-identical
molecules, diversity has to come from injected condition noise instead. Writes latents into the
gen_probe dir so decode_probe.py scores them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

OUT = Path("/root/autodl-tmp/work/gen_probe")
OUT.mkdir(parents=True, exist_ok=True)
N = 512
rng = np.random.default_rng(7)
g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth")
g.eval()

z = torch.from_numpy(rng.standard_normal((N, 512)).astype(np.float32))
conds = {
    "fixedc_small": np.repeat((rng.standard_normal((1, 768)) * 0.3).astype(np.float32), N, axis=0),
    "fixedc_unit": np.repeat(rng.standard_normal((1, 768)).astype(np.float32), N, axis=0),
}
stats = {}
with torch.no_grad():
    for name, c in conds.items():
        lat = g(z, torch.from_numpy(c)).numpy().reshape(N, -1)
        np.save(OUT / f"{name}.npy", lat)
        stats[name] = {"norm_mean": float(np.linalg.norm(lat, axis=1).mean()),
                       "pairwise_cos_mean": float(
                           torch.nn.functional.cosine_similarity(
                               torch.from_numpy(lat[:256]), torch.from_numpy(lat[256:]), dim=1).mean())}
        print(name, stats[name], flush=True)
(OUT / "fixedc_stats.json").write_text(json.dumps(stats, indent=1))
print("wrote", OUT)

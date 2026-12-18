"""Can the released conditional discriminator judge (ligand, condition) pairs?

If C_Discriminator's own 768->512 projection was shipped, it defines the *native* condition space
(768-d) and we can use it as supervision for a pocket->condition adapter. This probe checks
  (a) which tensors the checkpoint actually contains,
  (b) how D_c scores real ligands under conditions of varying magnitude,
so we know whether D_c is usable before committing to an adapter.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Discriminator import Discriminator, C_Discriminator  # noqa: E402

CK = f"{REPO}/storage/cross_dock/mol_cross"
OUT = Path("/root/autodl-tmp/work/adapter_pilot")
OUT.mkdir(parents=True, exist_ok=True)

d = torch.load(f"{CK}/c_discriminator.pth", map_location="cpu")
print("checkpoint top-level keys:", list(d.keys()))
sd = d.get("model", d)
print("state_dict tensors:", len(sd))
print("has condition_MLE:", [k for k in sd if "condition_MLE" in k][:4])
print("first tensors:", [(k, tuple(v.shape)) for k, v in list(sd.items())[:4]])

Dc = C_Discriminator((1, 512))
missing, unexpected = Dc.load_state_dict(sd, strict=False)
print("missing keys:", len(missing), missing[:5])
print("unexpected keys:", len(unexpected), unexpected[:5])
Dc.eval()

D = Discriminator((1, 512))
D.load(f"{CK}/discriminator.pth")
D.eval()

# real ligand latents from the official space
lat = np.load("/root/autodl-tmp/work/official_space/train_latents.npy", mmap_mode="r")
n = 256
fml = torch.from_numpy(np.asarray(lat[:n], dtype=np.float32).reshape(n, -1))
rng = np.random.default_rng(0)

rows = []
with torch.no_grad():
    print("D(Fm) mean:", float(D(fml).mean()))
    for r in (0.0, 0.3, 1.0, 3.0, 10.0, 30.0):
        c = torch.from_numpy((rng.standard_normal((n, 768)) * r).astype(np.float32))
        s = Dc(fml, c).mean().item()
        rows.append({"cond_norm": round(float(torch.linalg.norm(c, dim=1).mean()), 2),
                     "scale": r, "Dc_mean": round(s, 4)})
        print(f"scale {r:>5} |c| {rows[-1]['cond_norm']:>7} D_c(Fm, c) = {s:.4f}")

# same condition repeated (a 'per-pocket' condition) for all ligands
with torch.no_grad():
    c = torch.from_numpy((rng.standard_normal((1, 768)) * 1.0).astype(np.float32)).repeat(n, 1)
    print("D_c(Fm, shared c) =", float(Dc(fml, c).mean()))

(OUT / "dc_probe.json").write_text(json.dumps({"rows": rows}, indent=1))
print("wrote", OUT / "dc_probe.json")

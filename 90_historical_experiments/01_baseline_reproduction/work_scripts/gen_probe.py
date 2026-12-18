"""Stage A: sample the official (conditional) generator with several condition variants.

The shipped generator.pth stores only `model` (z + MLE(cond) -> DDC latent); the 768->512
`condition_MLE` projection was never saved. So we hold the generator core fixed and vary the
condition to learn (a) whether its output even lands in the official DDC latent manifold, and
(b) how sensitive decoding is to the condition.

Writes latents to OUT so decode_probe.py (TF env) can score them.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth")
    ap.add_argument("--out", default="/root/autodl-tmp/work/gen_probe")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    g = C_Generator.load(args.ckpt)
    g.eval()
    print("data_shape", g.data_shape, "latent_dim", g.latent_dim, "condition_dim", g.condition_dim)

    z = torch.from_numpy(rng.standard_normal((args.n, 512)).astype(np.float32))
    variants = {
        "zero_cond": np.zeros((args.n, 768), dtype=np.float32),
        "unit_cond_0.1": rng.standard_normal((args.n, 768)).astype(np.float32) * 0.1,
        "unit_cond_1.0": rng.standard_normal((args.n, 768)).astype(np.float32),
    }
    stats = {}
    with torch.no_grad():
        for name, cond in variants.items():
            lat = g(z, torch.from_numpy(cond)).numpy().reshape(args.n, -1)
            np.save(out / f"{name}.npy", lat)
            stats[name] = {
                "norm_mean": float(np.linalg.norm(lat, axis=1).mean()),
                "norm_sd": float(np.linalg.norm(lat, axis=1).std()),
                "abs_mean": float(np.abs(lat).mean()),
                "finite": bool(np.isfinite(lat).all()),
            }
            print(name, stats[name], flush=True)

    # reference: official DDC latents of real ligands have norm ~27 (measured earlier)
    (out / "gen_stats.json").write_text(json.dumps(stats, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

"""Generate for the 47 official test pockets using the recovered condition regressor.

Writes two latent sets:
  matched/  : each pocket uses its own predicted condition
  permuted/ : each pocket uses another pocket's condition (specificity control)
Each pocket gets --n samples with z ~ N(0, I).
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

CK = f"{REPO}/storage/cross_dock/mol_cross"
DATA = Path("/root/autodl-tmp/work/adapter_data")
REG = Path("/root/autodl-tmp/work/cond_regressor")
OUT = Path("/root/autodl-tmp/work/testgen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond-norm", type=float, default=0.0,
                    help="if >0, rescale every predicted condition to this L2 norm (regression "
                         "shrinks conditions toward the mean; the inversion targets sit at ~7.6)")
    ap.add_argument("--out", default="/root/autodl-tmp/work/testgen")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    from fit_condition_regressor import Regressor  # noqa: E402  (same package dir)
    ck = torch.load(REG / "regressor.pt", map_location="cpu")
    model = Regressor()
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    mu, sd = ck["mu"], ck["sd"]

    test = np.load(DATA / "test.npz")
    pocket = (test["pocket"].astype(np.float32) - mu) / sd
    p = torch.from_numpy(pocket).to(device)
    with torch.no_grad():
        c = model(p)
        if args.cond_norm > 0:
            c = torch.nn.functional.normalize(c, dim=1) * args.cond_norm
        c_perm = c[torch.randperm(len(c))]
    print(f"test pockets {len(c)} | cond norm matched {float(torch.linalg.norm(c, dim=1).mean()):.2f} "
          f"permuted {float(torch.linalg.norm(c_perm, dim=1).mean()):.2f}", flush=True)

    g = C_Generator.load(f"{CK}/2000_generator.pth").to(device).eval()
    base = Path(args.out)
    for tag, cond in (("matched", c), ("permuted", c_perm)):
        d = base / tag
        d.mkdir(parents=True, exist_ok=True)
        lats, ids = [], []
        with torch.no_grad():
            for i in range(len(cond)):
                z = torch.randn(args.n, 512, device=device)
                lat = g.model(torch.cat([z, cond[i:i + 1].repeat(args.n, 1)], dim=1))
                lats.append(lat.cpu().numpy())
                ids.append(np.full(args.n, i, dtype=np.int32))
        np.save(d / "latents.npy", np.concatenate(lats).astype(np.float32))
        np.save(d / "pocket_index.npy", np.concatenate(ids))
        print(tag, "saved", np.concatenate(lats).shape, flush=True)

    np.save(OUT / "conditions_matched.npy", c.detach().cpu().numpy())


if __name__ == "__main__":
    main()

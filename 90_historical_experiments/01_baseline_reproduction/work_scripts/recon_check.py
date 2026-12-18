"""Decode G(0, c*) for real training pairs and compare against the true ligand.

Separates two failure modes:
  (a) the inversion target is bad (latent is close, molecule is not),
  (b) the regressor is bad (c* is fine, predicted c is not).
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

CK = f"{REPO}/storage/cross_dock/mol_cross"
AD = Path("/root/autodl-tmp/work/adapter_data")
INV = Path("/root/autodl-tmp/work/inversion")
OUT = Path("/root/autodl-tmp/work/recon_check")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    g = C_Generator.load(f"{CK}/2000_generator.pth").to(device).eval()
    c_star = np.load(INV / "c_star_train.npy", mmap_mode="r")
    err = np.load(INV / "c_star_train_err.npy")
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(err), size=args.pairs, replace=False)

    c = torch.from_numpy(np.asarray(c_star[idx], dtype=np.float32)).to(device)
    z = torch.zeros(len(idx), 512, device=device)
    with torch.no_grad():
        lat = g.model(torch.cat([z, c], dim=1)).cpu().numpy()

    np.save(OUT / "latents.npy", lat.astype(np.float32))
    rows = list(csv.DictReader(open("/root/autodl-tmp/work/official_space/train_rows.csv")))
    refs = [rows[int(i)]["smiles"] for i in idx]
    (OUT / "refs.json").write_text(json.dumps({"idx": idx.tolist(), "refs": refs,
                                               "inv_err": err[idx].tolist()}))
    print(f"wrote {len(lat)} latents for pairs; inversion err mean "
          f"{float(err[idx].mean()):.4f}", flush=True)


if __name__ == "__main__":
    main()

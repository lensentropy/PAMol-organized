"""Invert the frozen generator for every official training pair.

For each (pocket, ligand) row: solve min_c ||G(0, c) - Fm|| with c free, starting from 0.
Yields c* (53268, 512) -- the condition under which the released generator reproduces the real
ligand latent -- plus the achieved relative error. This c* is the supervised target for the
missing condition encoder.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

CK = f"{REPO}/storage/cross_dock/mol_cross"
DATA = Path("/root/autodl-tmp/work/adapter_data")
OUT = Path("/root/autodl-tmp/work/inversion")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=0.05)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = C_Generator.load(f"{CK}/2000_generator.pth").to(device).eval()
    for p in g.parameters():
        p.requires_grad_(False)

    data = np.load(DATA / "train.npz")
    lig = torch.from_numpy(data["ligand"].astype(np.float32)).reshape(-1, 512)
    n = len(lig)
    print(f"{n} pairs, chunk {args.chunk}, steps {args.steps}", flush=True)

    c_star = np.zeros((n, 512), dtype=np.float32)
    err = np.zeros(n, dtype=np.float32)

    for start in range(0, n, args.chunk):
        end = min(start + args.chunk, n)
        y = lig[start:end].to(device)
        m = end - start
        z = torch.zeros(m, 512, device=device)
        c = torch.zeros(m, 512, device=device, requires_grad=True)
        opt = torch.optim.Adam([c], lr=args.lr)
        for _ in range(args.steps):
            loss = F.mse_loss(g.model(torch.cat([z, c], 1)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = g.model(torch.cat([z, c], 1))
            rel = (torch.linalg.norm(pred - y, dim=1) / torch.linalg.norm(y, dim=1))
        c_star[start:end] = c.detach().cpu().numpy()
        err[start:end] = rel.cpu().numpy()
        print(f"{end}/{n} done | rel_err mean {float(rel.mean()):.4f} "
              f"p95 {float(np.quantile(err[start:end], 0.95)):.4f} | c_norm "
              f"{float(torch.linalg.norm(c, dim=1).mean()):.2f}", flush=True)

    np.save(OUT / "c_star_train.npy", c_star)
    np.save(OUT / "c_star_train_err.npy", err)
    summary = {
        "n": int(n), "steps": args.steps, "lr": args.lr, "z": "zeros",
        "rel_err_mean": float(err.mean()), "rel_err_median": float(np.median(err)),
        "rel_err_p95": float(np.quantile(err, 0.95)),
        "frac_err_below_0.10": float((err < 0.10).mean()),
        "c_norm_mean": float(np.linalg.norm(c_star, axis=1).mean()),
    }
    (OUT / "summary_train.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

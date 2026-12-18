"""Can the frozen generator represent real ligands? (generator inversion)

For real pairs (pocket, Fm) solve  min_c ||G(z, c) - Fm||^2  with z fixed, then compare the residual
to a trivial baseline. If the residual is small, c* is a usable regression target for the missing
condition encoder, and we can train the adapter by plain supervision instead of a GAN against a
frozen (and easily gamed) critic.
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
    ap.add_argument("--pairs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--radius", type=float, default=0.0, help="0 = unconstrained")
    ap.add_argument("--tag", default="probe")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = C_Generator.load(f"{CK}/2000_generator.pth").to(device).eval()
    for p in g.parameters():
        p.requires_grad_(False)

    data = np.load(DATA / "train.npz")
    lig = torch.from_numpy(data["ligand"].astype(np.float32)).reshape(-1, 512)[: args.pairs].to(device)
    pocket = torch.from_numpy(data["pocket"].astype(np.float32))[: args.pairs].to(device)

    n = lig.shape[0]
    z = torch.zeros(n, 512, device=device)
    c = torch.zeros(n, 512, device=device, requires_grad=True)
    opt = torch.optim.Adam([c], lr=args.lr)

    def rel(x, y):
        return float((torch.linalg.norm(x - y, dim=1) / torch.linalg.norm(y, dim=1)).mean())

    # baselines: predicting the mean ligand, and predicting from a random direction
    mean_pred = lig.mean(0, keepdim=True).expand_as(lig)
    base_mean = rel(mean_pred, lig)
    rng = np.random.default_rng(0)
    rand_c = torch.from_numpy(rng.standard_normal((n, 512)).astype(np.float32) * 5).to(device)
    with torch.no_grad():
        rand_pred = g.model(torch.cat([z, rand_c], 1))
    base_rand = rel(rand_pred, lig)

    hist = []
    for step in range(1, args.steps + 1):
        pred = g.model(torch.cat([z, c], 1))
        loss = F.mse_loss(pred, lig)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if args.radius > 0:
            with torch.no_grad():
                c.mul_(args.radius / (torch.linalg.norm(c, dim=1, keepdim=True) + 1e-9))
        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                r = rel(pred, lig)
            hist.append({"step": step, "mse": round(float(loss), 3),
                         "rel_err": round(r, 4), "c_norm": round(float(torch.linalg.norm(c, dim=1).mean()), 2)})
            print(hist[-1], flush=True)

    with torch.no_grad():
        pred = g.model(torch.cat([z, c], 1))
        final_rel = rel(pred, lig)
        pocket_cos = float(torch.nn.functional.cosine_similarity(pocket, pocket).mean())
    summary = {"pairs": n, "steps": args.steps, "radius": args.radius,
               "baseline_mean_rel": round(base_mean, 4),
               "baseline_random_cond_rel": round(base_rand, 4),
               "inversion_rel": round(final_rel, 4),
               "c_norm_mean": round(float(torch.linalg.norm(c, dim=1).mean()), 2)}
    print(json.dumps(summary, indent=1))
    (OUT / f"summary_{args.tag}.json").write_text(json.dumps(summary, indent=1))
    torch.save({"c": c.detach().cpu()}, OUT / f"c_{args.tag}.pt")


if __name__ == "__main__":
    main()

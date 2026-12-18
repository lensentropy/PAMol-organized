"""Supervised regression  pocket(768) -> c*(512)  (the recovered condition).

Split is GROUPED BY POCKET (identical pocket feature vectors are the same pocket), so a held-out
pocket never shares ligands with training. Reports held-out cosine/MSE against the inversion target.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path("/root/autodl-tmp/work/adapter_data")
INV = Path("/root/autodl-tmp/work/inversion")
OUT = Path("/root/autodl-tmp/work/cond_regressor")


class Regressor(nn.Module):
    def __init__(self, in_dim=768, out_dim=512, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cos-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = np.load(DATA / "train.npz")
    pocket = data["pocket"].astype(np.float32)
    c_star = np.load(INV / "c_star_train.npy")
    err = np.load(INV / "c_star_train_err.npy")
    keep = err < np.quantile(err, 0.95)          # drop the worst inversions from supervision
    pocket, c_star = pocket[keep], c_star[keep]

    mu = pocket.mean(0)
    sd = pocket.std(0) + 1e-6
    pocket = (pocket - mu) / sd

    # group by pocket identity (identical standardized feature rows)
    _, group = np.unique(np.round(pocket, 5), axis=0, return_inverse=True)
    uniq = np.unique(group)
    rng = np.random.default_rng(args.seed)
    val_groups = set(rng.choice(uniq, size=max(1, int(0.1 * len(uniq))), replace=False).tolist())
    is_val = np.array([g in val_groups for g in group])
    print(f"rows {len(pocket)} | groups {len(uniq)} | val rows {is_val.sum()} ({is_val.mean()*100:.1f}%)",
          flush=True)

    x = torch.from_numpy(pocket)
    y = torch.from_numpy(c_star)
    xtr, ytr = x[~is_val].to(device), y[~is_val].to(device)
    xva, yva = x[is_val].to(device), y[is_val].to(device)

    model = Regressor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    n = len(xtr)
    history = []
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, device=device)
        model.train()
        tot = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            pred = model(xtr[idx])
            loss = F.mse_loss(pred, ytr[idx]) + args.cos_weight * (1 - F.cosine_similarity(pred, ytr[idx], dim=1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(xva)
            val_mse = float(F.mse_loss(pv, yva))
            val_cos = float(F.cosine_similarity(pv, yva, dim=1).mean())
            # cosine to the mean target of the pocket (how much is pocket-specific vs generic)
            rec = {"epoch": epoch, "train_loss": round(tot / n, 5),
                   "val_mse": round(val_mse, 5), "val_cos": round(val_cos, 4)}
            history.append(rec)
        if epoch % 5 == 0 or epoch == 1:
            print(json.dumps(rec), flush=True)

    torch.save({"model": model.state_dict(), "mu": mu, "sd": sd}, OUT / "regressor.pt")
    (OUT / "history.json").write_text(json.dumps(history, indent=1))
    print("saved", OUT / "regressor.pt")


if __name__ == "__main__":
    main()

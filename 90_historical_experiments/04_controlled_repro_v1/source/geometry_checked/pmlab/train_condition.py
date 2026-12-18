#!/usr/bin/env python3
"""Train the E0 condition head: frozen F_p (768) -> pocket-mean c* (512).

Target = per-pocket mean of the per-ligand DDC-inversion condition c*.  This is
the pocket-identifiable component; the ligand-specific residual is intentionally
left to the generator's z.  Train pockets exclude the fixed 100-pocket dev set.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self, in_dim=768, out_dim=512, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def scores(pred_z, target_z, mean, std):
    p = pred_z * std + mean
    t = target_z * std + mean
    return {
        "mse_z": float(F.mse_loss(pred_z, target_z)),
        "cos_z": float(F.cosine_similarity(pred_z, target_z, dim=1).mean()),
        "cos_raw": float(F.cosine_similarity(p, t, dim=1).mean()),
        "r2_z": float(1 - ((pred_z - target_z) ** 2).sum() / ((target_z - target_z.mean(0, keepdim=True)) ** 2).sum()),
        "norm_ratio": float((p.norm(dim=1) / t.norm(dim=1)).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--out", default=str(Path.home() / "pamol-modlab/checkpoints/condition_e0.pt"))
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(args.data)
    tr = np.load(root / "train_pockets.npz", allow_pickle=True)
    te = np.load(root / "test_pockets.npz", allow_pickle=True)
    fp = tr["fp"].astype(np.float32)
    cmean = tr["cmean"].astype(np.float32)
    is_dev = tr["is_dev"].astype(bool)
    mu = tr["cond_mean"].astype(np.float32)
    sd = tr["cond_std"].astype(np.float32)
    scale = float(np.std(fp))
    x = torch.from_numpy(fp / scale)
    y = torch.from_numpy((cmean - mu) / sd)
    tr_idx = np.flatnonzero(~is_dev)
    va_idx = np.flatnonzero(is_dev)
    print(f"train {len(tr_idx)} dev {len(va_idx)} fp_scale {scale:.3f}", flush=True)
    model = Head().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best = {"score": -1e9, "state": None, "epoch": -1}
    xt = x[tr_idx].to(dev); yt = y[tr_idx].to(dev)
    xv = x[va_idx].to(dev); yv = y[va_idx].to(dev)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = torch.from_numpy(rng.permutation(len(tr_idx)))
        model.train()
        losses = []
        for s in range(0, len(perm), args.batch):
            ii = perm[s:s + args.batch]
            p = model(xt[ii])
            loss = F.mse_loss(p, yt[ii]) + 0.25 * (1 - F.cosine_similarity(p, yt[ii], dim=1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                pv = model(xv)
                sc = scores(pv, yv, torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev))
            if sc["cos_raw"] > best["score"]:
                best = {"score": sc["cos_raw"], "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch, "val": sc}
            if epoch % 50 == 0:
                print(epoch, "loss", np.mean(losses), "val", json.dumps(sc), flush=True)
    model.load_state_dict(best["state"]); model.eval()
    with torch.no_grad():
        pv = model(xv)
        val = scores(pv, yv, torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev))
        ptr = model(x).cpu().numpy()
        pte = model(torch.from_numpy(te["fp"].astype(np.float32) / scale).to(dev)).cpu().numpy()
    # raw and z predictions, all pockets
    pred_train_raw = ptr * sd + mu
    pred_test_raw = pte * sd + mu
    ckpt = Path(args.out); ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cond_mean": mu, "cond_std": sd,
                "fp_scale": scale, "val": val, "best_epoch": best["epoch"],
                "train_pockets": int(len(tr_idx)), "dev_pockets": int(len(va_idx)),
                "target": "pocket-mean c* from inversion/c_star_train.npy"}, ckpt)
    np.savez_compressed(root / "conditions_e0.npz",
                        train_pred=ptr.astype(np.float32), test_pred=pte.astype(np.float32),
                        train_pred_raw=pred_train_raw.astype(np.float32),
                        test_pred_raw=pred_test_raw.astype(np.float32),
                        cond_mean=mu, cond_std=sd, fp_scale=np.asarray([scale], np.float32))
    report = {"checkpoint": str(ckpt), "elapsed_s": time.time() - t0,
              "epochs": args.epochs, "best_epoch": best["epoch"], "val": val,
              "train_pockets": int(len(tr_idx)), "dev_pockets": int(len(va_idx)),
              "fp_scale": scale, "cmean_norm_mean": float(np.linalg.norm(cmean, axis=1).mean())}
    (ckpt.parent / "condition_e0.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()

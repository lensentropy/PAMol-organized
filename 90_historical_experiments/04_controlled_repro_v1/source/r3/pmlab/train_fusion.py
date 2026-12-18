#!/usr/bin/env python3
"""D4: replace MCF with a trained Concat+MLP fusion on the same P_h/TAPE inputs."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import PocketData


class ConcatMLP(nn.Module):
    def __init__(self, in_dim=1536, hidden=1024, out_dim=768):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.LayerNorm(hidden),
                                 nn.Linear(hidden, out_dim))

    def forward(self, ph, ps):
        return self.net(torch.cat([ph, ps], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--out", default=str(Path.home() / "pamol-modlab/checkpoints/fusion_concat.pt"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    data = PocketData(args.data)
    tr = np.flatnonzero(~data.is_dev); va = np.flatnonzero(data.is_dev)
    ph = torch.from_numpy(data.ph); ps = torch.from_numpy(data.ps)
    target = torch.from_numpy(data.fp_unit)
    model = ConcatMLP().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    best = {"cos": -1, "state": None, "epoch": -1}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); order = rng.permutation(tr)
        for s in range(0, len(order), args.batch):
            ii = torch.from_numpy(order[s:s + args.batch])
            pred = F.normalize(model(ph[ii].to(args.device), ps[ii].to(args.device)), dim=1) * (768 ** 0.5)
            tgt = target[ii].to(args.device)
            loss = (1 - F.cosine_similarity(pred, tgt, dim=1)).mean() + 0.1 * F.mse_loss(pred, tgt)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            cos = []
            for s in range(0, len(va), 512):
                ii = torch.from_numpy(va[s:s + 512])
                pred = F.normalize(model(ph[ii].to(args.device), ps[ii].to(args.device)), dim=1)
                tgt = F.normalize(target[ii].to(args.device), dim=1)
                cos.append(F.cosine_similarity(pred, tgt, dim=1).cpu())
            cos = float(torch.cat(cos).mean())
        print(json.dumps({"epoch": ep, "val_cos": cos, "minutes": round((time.time()-t0)/60, 2)}), flush=True)
        if cos > best["cos"]:
            best = {"cos": cos, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": ep}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best["state"], "val_cos": best["cos"], "epoch": best["epoch"],
                "params": sum(p.numel() for p in model.parameters()), "args": vars(args)}, args.out)
    (Path(args.out).with_suffix(".json")).write_text(json.dumps({"val_cos": best["cos"], "epoch": best["epoch"],
                                                                 "params": sum(p.numel() for p in model.parameters())}, indent=1))
    print("best", best["cos"], "params", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()

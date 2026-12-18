#!/usr/bin/env python3
"""D6: dual-critic scores, gradients, mode collapse and condition matching."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import RowData
from .models import Critic, SupervisedCritic, make_generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    name, cond = ck["name"], ck["cond"]
    if name not in ("g1", "g2", "g3") or ck.get("critic") is None:
        raise SystemExit("not a GAN checkpoint with critics")
    rows = RowData(args.data)
    dev = np.flatnonzero(rows.is_dev)
    ii = np.random.default_rng(args.seed).choice(dev, size=min(args.n, len(dev)), replace=False)
    x = torch.from_numpy(rows.x_z[ii]).to(args.device)
    c = torch.from_numpy(rows.cond[ii]).to(args.device)
    g = make_generator(name, cond).to(args.device)
    g.load_state_dict(ck["ema"] if "ema" in ck else ck["model"]); g.eval()
    d = Critic(512).to(args.device); d.load_state_dict(ck["critic"]); d.eval()
    sd = SupervisedCritic(g.cond.out_dim).to(args.device); sd.load_state_dict(ck["sd"]); sd.eval()
    zdim = 512
    z = torch.randn(len(ii), zdim, device=args.device, generator=torch.Generator(device=args.device).manual_seed(args.seed))
    with torch.no_grad():
        fake = g(z, c)
        cc = g.cond(c)
        rng = np.random.default_rng(args.seed + 1)
        perm = rng.permutation(len(ii))
        wrong = c[perm]
        cw = g.cond(wrong)
        dr = d(x).cpu().numpy().ravel(); df = d(fake).cpu().numpy().ravel()
        sr = sd(x, cc).cpu().numpy().ravel(); sf = sd(fake, cc).cpu().numpy().ravel()
        sw = sd(fake, cw).cpu().numpy().ravel()
        # score gap under correct vs wrong condition (condition matching)
        gap = (sf - sw).mean()
        # gradient norms at real/fake
        def gradnorm(module, *inputs):
            module.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = module(*inputs).sum()
                out.backward()
            return float(torch.sqrt(sum((p.grad ** 2).sum() for p in module.parameters() if p.grad is not None)))
        gd = gradnorm(d, x.detach().clone().requires_grad_(True))
        gsd = gradnorm(sd, x.detach().clone().requires_grad_(True), cc)
        # mode collapse: unique rows, pairwise cosine
        f32 = fake.cpu().numpy()
        uniq = len(np.unique(np.round(f32, 3), axis=0))
        unit = f32 / np.maximum(np.linalg.norm(f32, axis=1, keepdims=True), 1e-9)
        cos = (unit @ unit.T)
        n = len(unit)
        pair = (cos.sum() - np.trace(cos)) / max(n * (n - 1), 1)
    out = {"name": name, "cond": cond, "n": int(len(ii)),
           "D_real_mean": float(dr.mean()), "D_fake_mean": float(df.mean()),
           "D_auc_real_vs_fake": float(roc_auc_score(np.r_[np.ones(len(dr)), np.zeros(len(df))], np.r_[dr, df])),
           "SD_real_mean": float(sr.mean()), "SD_fake_correct_mean": float(sf.mean()),
           "SD_fake_wrong_mean": float(sw.mean()), "SD_condition_gap": float(gap),
           "SD_auc_correct_vs_wrong": float(roc_auc_score(np.r_[np.ones(len(sf)), np.zeros(len(sw))], np.r_[sf, sw])),
           "grad_norm_D_real": gd, "grad_norm_SD_real": gsd,
           "fake_norm_mean": float(np.linalg.norm(f32, axis=1).mean()),
           "real_norm_mean": float(np.linalg.norm(rows.x_z[ii], axis=1).mean()),
           "unique_rounded_rows": int(uniq), "unique_fraction": float(uniq / len(ii)),
           "pairwise_cosine": float(pair)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()



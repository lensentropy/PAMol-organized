"""Train one (prior head x condition source) cell of the ablation grid.

    python train.py --head flow  --cond hgnn
    python train.py --head gauss --cond tape
    python train.py --head point --cond none

Each run writes <out>/ckpt.pt plus <out>/log.jsonl and a config.json, so runs are
self-describing and can be sampled by sample.py without extra bookkeeping.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fmcore import (D_COND, EMA, FEAT, HEADS, ROOT, Backbone, Norm, SizeEmb,
                    cfm_loss, load_cond, load_latents)

torch.set_float32_matmul_precision("high")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", choices=list(HEADS), required=True)
    ap.add_argument("--cond", choices=["hgnn", "tape", "none"], required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--val", type=int, default=5000, help="held-out tail rows")
    ap.add_argument("--drop-cond", type=float, default=0.1, help="CFG condition dropout (flow only)")
    ap.add_argument("--clip", type=float, default=6.0, help="clip z-scored latents to +-clip")
    ap.add_argument("--d-h", type=int, default=1024)
    ap.add_argument("--latents", choices=["reenc", "raw"], default="reenc",
                    help="reenc = stereo-stripped, charset-safe latents (85%% of rows); "
                         "raw = the original stored array (58%% of rows are charset junk)")
    ap.add_argument("--proj", default="", help="PCA projection npz, e.g. proj_k64.npz")
    ap.add_argument("--no-mask", action="store_true", help="keep unusable rows too")
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian noise on x1 during training")
    ap.add_argument("--ot", action="store_true", help="minibatch OT pairing instead of independent coupling")
    ap.add_argument("--size", action="store_true", help="condition on the ligand heavy-atom count")
    ap.add_argument("--size-drop", type=float, default=0.1, help="drop the size token during training")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=4, help="residual blocks (flowres only)")
    ap.add_argument("--val-mode", choices=["random", "tail"], default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    out = Path(args.out or (ROOT / f"runs/{args.head}_{args.cond}"))
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- tensors
    if args.latents == "reenc":
        from fmcore import FEAT
        x_np = np.load(FEAT / "reenc_train_512.npy").astype(np.float32)
        mask = np.load(FEAT / "reenc_train_mask.npy")
    else:
        x_np = np.asarray(load_latents(), dtype=np.float32)
        mask = np.load(ROOT / "clean_mask.npy") if (ROOT / "clean_mask.npy").exists() else None
    c_np = np.asarray(load_cond(args.cond, "train"), dtype=np.float32)
    assert len(x_np) == len(c_np), f"misaligned: {len(x_np)} latents vs {len(c_np)} conditions"
    ha_np = np.load(FEAT / "ha_train.npy").astype(np.float32)
    if mask is not None and not args.no_mask:
        print(f"keeping {int(mask.sum())}/{len(mask)} rows ({mask.mean():.1%})", flush=True)
        x_np, c_np, ha_np = x_np[mask], c_np[mask], ha_np[mask]
    d_lat = x_np.shape[1]
    if args.proj:
        pj = np.load(args.proj)
        mean, comps = pj["mean"], pj["comps"]
        x_np = (x_np - mean) @ comps.T
        d_lat = comps.shape[0]
        print(f"projected to {d_lat} dims "
              f"(explained {float(pj['explained'].sum()):.4f})", flush=True)
    n_val = args.val
    if args.val_mode == "random":
        perm = np.random.default_rng(args.seed).permutation(len(x_np))
        va, tr = perm[:n_val], perm[n_val:]
        xtr, xva, ctr, cva = x_np[tr], x_np[va], c_np[tr], c_np[va]
        htr, hva = ha_np[tr], ha_np[va]
    else:
        xtr, xva, ctr, cva = x_np[:-n_val], x_np[-n_val:], c_np[:-n_val], c_np[-n_val:]
        htr, hva = ha_np[:-n_val], ha_np[-n_val:]
    norm = Norm.fit(xtr, ctr)
    norm.save(out / "norm.json")
    xm, xs, cm, cs = norm.torch(dev)

    def std_x(a):
        z = (torch.as_tensor(a, device=dev) - xm) / xs
        return z.clamp(-args.clip, args.clip)

    def std_c(a):
        return (torch.as_tensor(a, device=dev) - cm) / cs

    X = std_x(xtr)
    C = std_c(ctr) if args.cond != "none" else torch.zeros(len(xtr), D_COND, device=dev)
    Xv = std_x(xva)
    Cv = std_c(cva) if args.cond != "none" else torch.zeros(len(xva), D_COND, device=dev)
    HA = torch.as_tensor(htr, device=dev)
    HAv = torch.as_tensor(hva, device=dev)
    print(f"train {tuple(X.shape)}  val {tuple(Xv.shape)}  cond={args.cond} head={args.head}", flush=True)

    # ------------------------------------------------------------------ model
    backbone = Backbone(D_COND, args.d_h).to(dev)
    extra = {"width": args.width}
    if args.head == "flowres":
        extra["depth"] = args.depth
    head = HEADS[args.head](d_h=args.d_h, d_x=d_lat, **extra).to(dev)
    size_emb = SizeEmb(args.d_h).to(dev) if args.size else None
    mods = {"backbone": backbone, "head": head}
    if size_emb is not None:
        mods["size"] = size_emb
    params = [p for m in mods.values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99))
    ema = EMA(mods, decay=0.999)

    def context(c, ha):
        h = backbone(c)
        if size_emb is not None:
            h = h + size_emb(ha)
        return h

    def lr_at(step):
        if step < args.warmup:
            return args.lr * step / max(1, args.warmup)
        p = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))

    def loss_of(h, x):
        if args.head in ("flow", "flowres"):
            t = torch.rand(len(x), device=dev)
            return cfm_loss(head, h, x, t, ot=bool(args.ot))
        return head.loss(h, x)

    log = (out / "log.jsonl").open("w")

    def evaluate():
        backbone.eval(); head.eval()
        with torch.no_grad():
            tot = 0.0
            for i in range(0, len(Xv), 4096):
                h = context(Cv[i:i + 4096], HAv[i:i + 4096])
                tot += loss_of(h, Xv[i:i + 4096]).item() * len(Xv[i:i + 4096])
        backbone.train(); head.train()
        return tot / len(Xv)

    t0 = time.time()
    best = float("inf")
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx = torch.randint(0, len(X), (args.bs,), device=dev)
        x = X[idx]
        if args.noise > 0:
            x = x + args.noise * torch.randn_like(x)
        c = C[idx]
        if args.head in ("flow", "flowres") and args.drop_cond > 0:
            drop = torch.rand(args.bs, 1, device=dev) < args.drop_cond
            c = torch.where(drop, backbone.null_cond.expand(args.bs, -1), c)
        ha_b = HA[idx]
        if size_emb is not None and args.size_drop > 0:
            drop = torch.rand(len(idx), device=dev) < args.size_drop
            ha_b = torch.where(drop, HA.mean().expand_as(ha_b), ha_b)
        h = context(c, ha_b)
        loss = loss_of(h, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        ema.update()

        if step % 200 == 0 or step == args.steps - 1:
            rec = {"step": step, "lr": round(lr_at(step), 6), "train": round(loss.item(), 5),
                   "elapsed_s": round(time.time() - t0, 1)}
            if step % 1000 == 0 or step == args.steps - 1:
                rec["val"] = round(evaluate(), 5)
                if rec["val"] < best:
                    best = rec["val"]
                    torch.save({"head": args.head, "cond": args.cond,
                                "backbone": backbone.state_dict(), "head_state": head.state_dict(),
                "size_state": (size_emb.state_dict() if size_emb is not None else None),
                                "ema": ema.shadow, "norm": json.loads((out / "norm.json").read_text()),
                                "args": {**vars(args), "d_lat": d_lat}, "val": best},
                               out / "ckpt_best.pt")
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)

    if hasattr(head, "calibrate"):
        head.calibrate(evaluate())
    torch.save({"head": args.head, "cond": args.cond,
                "backbone": backbone.state_dict(), "head_state": head.state_dict(),
                "size_state": (size_emb.state_dict() if size_emb is not None else None),
                "ema": ema.shadow, "norm": json.loads((out / "norm.json").read_text()),
                "args": {**vars(args), "d_lat": d_lat}, "val": best}, out / "ckpt.pt")
    (out / "config.json").write_text(json.dumps({"args": vars(args), "best_val": best}, indent=1))
    print(f"done in {time.time() - t0:.0f}s  best_val={best:.5f}  -> {out}", flush=True)


if __name__ == "__main__":
    main()










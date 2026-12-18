"""Paper features (TAPE + hypergraph HGNN + MCF) trained by supervision instead of adversarial play.

The authors never released HGNN/MCF weights, and end-to-end WGAN-GP needs ~2000 epochs (~36 h at
measured throughput). This trains the same two modules against the *inversion* target c* instead:

    (TAPE 768, hypergraph -> HGNN -> 768) -> MCF -> 512  ~  c*

c* comes from inverting the released generator (relative error 6.59%), so the condition space is the
official one; generation afterwards uses the frozen official generator.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys

sys.path.insert(0, "/root/autodl-tmp/work")
from train_paper_gan import HGNN, MCF, load_batch  # noqa: E402

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
OUT = W / "cond_paper"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rows-per-epoch", type=int, default=9600)
    ap.add_argument("--tag", default="sup")
    ap.add_argument("--target", choices=["cstar", "pocketmean"], default="cstar",
                    help="pocketmean removes the within-pocket (unpredictable) component")
    ap.add_argument("--wd", type=float, default=1e-4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    ad = np.load(W / "adapter_data/train.npz")
    feat_row = ad["feat_row"]
    tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
    cstar = np.load(W / "inversion/c_star_train.npy", mmap_mode="r")
    if args.target == "pocketmean":
        import csv as _csv
        _rows = list(_csv.DictReader(open(W / "official_space/train_rows.csv")))
        _keys = np.array([r["pdb_path"].split("/")[0] for r in _rows])
        _Y = np.asarray(cstar, dtype=np.float32)
        _uniq, _inv = np.unique(_keys, return_inverse=True)
        _sum = np.zeros((len(_uniq), _Y.shape[1]), dtype=np.float64)
        np.add.at(_sum, _inv, _Y)
        _cnt = np.bincount(_inv)
        _mean = (_sum / _cnt[:, None]).astype(np.float32)
        _Y = _mean[_inv]
        np.save(W / "inversion/c_star_pocketmean.npy", _Y)
        cstar = np.load(W / "inversion/c_star_pocketmean.npy", mmap_mode="r")
        print("target = pocket-mean c* (within-pocket component removed)", flush=True)
    err = np.load(W / "inversion/c_star_train_err.npy")
    lig = np.load(W / "official_space/train_latents.npy", mmap_mode="r").reshape(-1, 512)
    gdir = FEAT / "hgnn_graphs/train"

    keep = np.flatnonzero(err < np.quantile(err, 0.95))     # drop the worst inversions
    rng.shuffle(keep)
    split = int(0.9 * len(keep))
    tr_idx, va_idx = keep[:split], keep[split:]
    print(f"train {len(tr_idx)} | val {len(va_idx)}", flush=True)

    hgnn, mcf = HGNN().to(device), MCF().to(device)
    opt = torch.optim.AdamW(list(hgnn.parameters()) + list(mcf.parameters()), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    dummy_lig = np.zeros((len(lig), 512), dtype=np.float32)
    steps = min(len(tr_idx), args.rows_per_epoch) // args.batch
    log, t0 = [], time.time()
    best = 1e9
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(tr_idx))
        tot = 0.0
        hgnn.train(); mcf.train()
        for s in range(steps):
            batch = [int(tr_idx[order[s * args.batch + k]]) for k in range(args.batch)]
            X, Gg, M, Ps, _ = load_batch([(i, int(feat_row[i])) for i in batch],
                                         feat_row, tape, gdir, dummy_lig, device)
            ph = hgnn(X, Gg, M)
            pred = mcf(ph, Ps)
            tgt = torch.from_numpy(np.asarray(cstar[batch], dtype=np.float32)).to(device)
            loss = F.mse_loss(pred, tgt) + (1 - F.cosine_similarity(pred, tgt, dim=1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss)
        sched.step()

        if epoch % 2 == 0 or epoch == 1:
            hgnn.eval(); mcf.eval()
            with torch.no_grad():
                vals, cos = [], []
                for s in range(0, min(len(va_idx), 512), args.batch):
                    batch = [int(i) for i in va_idx[s:s + args.batch]]
                    X, Gg, M, Ps, _ = load_batch([(i, int(feat_row[i])) for i in batch],
                                                 feat_row, tape, gdir, dummy_lig, device)
                    pred = mcf(hgnn(X, Gg, M), Ps)
                    tgt = torch.from_numpy(np.asarray(cstar[batch], dtype=np.float32)).to(device)
                    vals.append(float(F.mse_loss(pred, tgt)))
                    cos.append(float(F.cosine_similarity(pred, tgt, dim=1).mean()))
            rec = {"epoch": epoch, "train": round(tot / max(steps, 1), 4),
                   "val_mse": round(float(np.mean(vals)), 4), "val_cos": round(float(np.mean(cos)), 4),
                   "minutes": round((time.time() - t0) / 60, 1)}
            log.append(rec)
            print(json.dumps(rec), flush=True)
            if rec["val_mse"] < best:
                best = rec["val_mse"]
                torch.save({"hgnn": hgnn.state_dict(), "mcf": mcf.state_dict(), "epoch": epoch,
                            "val_mse": best, "args": vars(args)}, OUT / f"{args.tag}_best.pt")

    torch.save({"hgnn": hgnn.state_dict(), "mcf": mcf.state_dict(), "epoch": args.epochs,
                "val_mse": best, "args": vars(args)}, OUT / f"{args.tag}_final.pt")
    (OUT / f"{args.tag}_log.json").write_text(json.dumps(log, indent=1))
    print("done | best val_mse", best)


if __name__ == "__main__":
    main()

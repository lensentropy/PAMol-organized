#!/usr/bin/env python3
"""Train one encoder replacement E1-E8 against the frozen E0 MCF output.

Per official row (53,268 train rows; 47,355 non-dev), the target is the E0 F_p
embedding of that row's own ligand-bound pocket PDB.  E1-E4 replace the
structure encoder with TAPE fixed; E5-E8 replace the sequence encoder with the
original HGNN structure fixed.  The MCF, generator, DDC and decoder are not
modified.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import PocketData, seq_to_ids
from .encoders import CachedProjectionEncoder, FeatureAligner, build_encoder
from .mcf import load_frozen_mcf


def pad_ids(seqs, max_len=1024):
    ids = np.zeros((len(seqs), max_len), np.int64)
    mask = np.zeros((len(seqs), max_len), bool)
    for i, s in enumerate(seqs):
        a, b = seq_to_ids(s, max_len)
        ids[i, :len(a)] = a
        mask[i, :len(b)] = True
    lens = mask.sum(1)
    if lens.max() < max_len:
        ids = ids[:, : lens.max()]
        mask = mask[:, : lens.max()]
    return torch.from_numpy(ids), torch.from_numpy(mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=["gcn", "gat", "sage", "egnn", "esm2", "prott5", "bilstm", "transformer"])
    ap.add_argument("--cache-name", default="", choices=["", "esm2_640", "prott5_1024"])
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--mcf", default=str(Path.home() / "bwm-pamol/r3/fields_pfull/hgnn_mcf_full_latest.pth"))
    ap.add_argument("--out", default=str(Path.home() / "pamol-modlab/checkpoints"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--feat-weight", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data = PocketData(args.data)
    if args.cache_name:
        in_dim = 640 if args.cache_name == "esm2_640" else 1024
        encoder, kind = CachedProjectionEncoder(in_dim), "sequence_cache"
    else:
        encoder, kind = build_encoder(args.name)
    encoder = encoder.to(args.device)
    hg, mcf = load_frozen_mcf(args.mcf, device=args.device)
    target = data.ph if kind == "structure" else data.ps
    cache = data.caches[args.cache_name][0] if args.cache_name else None
    tr_idx = np.flatnonzero(~data.is_dev)
    va_idx = np.flatnonzero(data.is_dev)
    aligner = FeatureAligner(768, target[tr_idx].mean(0)).to(args.device)
    params = list(encoder.parameters()) + list(aligner.parameters())
    trainable = [(n, p.numel()) for n, p in encoder.named_parameters() if p.requires_grad]
    print(json.dumps({"name": args.name, "kind": kind, "trainable_params": sum(n for _, n in trainable),
                      "n_train_rows": len(tr_idx), "n_dev_rows": len(va_idx),
                      "batch": args.batch, "accum": args.accum}), flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * int(np.ceil(len(tr_idx) / (args.batch * args.accum)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1))
    rng = np.random.default_rng(args.seed)
    history = []
    best = {"cos": -1.0, "state": None, "aligner": None, "epoch": -1, "val": {}}
    t0 = time.time()
    fpu = torch.from_numpy(data.fp_unit).to(args.device)

    def forward_batch(idx, train=True):
        if kind == "structure":
            b = data.graph_batch(idx, args.device)
            ph_hat = aligner(encoder(b["x"], b["g"], b["mask"], b["coords"]))
            ph_in, ps_in = ph_hat, b["ps"]
            feat_hat, feat_t = ph_hat, b["ph"]
        elif kind == "sequence_cache":
            ph_in = torch.from_numpy(data.ph[idx]).to(args.device)
            ps_hat = aligner(encoder(torch.from_numpy(cache[idx]).to(args.device)))
            ps_in = ps_hat
            feat_hat = ps_hat
            feat_t = torch.from_numpy(data.ps[idx]).to(args.device)
        else:
            seqs = [data.train_seq[i] for i in idx]
            ids, mask = pad_ids(seqs)
            ids, mask = ids.to(args.device), mask.to(args.device)
            ph_in = torch.from_numpy(data.ph[idx]).to(args.device)
            ps_hat = aligner(encoder(seqs=seqs, ids=ids, mask=mask))
            ps_in = ps_hat
            feat_hat = ps_hat
            feat_t = torch.from_numpy(data.ps[idx]).to(args.device)
        fp = mcf(ph_in, ps_in)
        target_z = fpu[torch.as_tensor(idx, dtype=torch.long).to(args.device)]
        pred = F.normalize(fp, dim=1) * (768 ** 0.5)
        cos = F.cosine_similarity(pred, target_z, dim=1).mean()
        loss_fp = (1 - cos) + 0.1 * F.mse_loss(pred, target_z)
        loss_feat = F.mse_loss(F.layer_norm(feat_hat, (768,)), F.layer_norm(feat_t, (768,))) + \
            (1 - F.cosine_similarity(feat_hat, feat_t, dim=1)).mean()
        return loss_fp + args.feat_weight * loss_feat, loss_fp.detach(), loss_feat.detach()

    for step in range(args.warmup):
        ii = rng.choice(tr_idx, size=min(args.batch, len(tr_idx)), replace=False)
        if kind == "structure":
            b = data.graph_batch(ii, args.device)
            feat_hat = aligner(encoder(b["x"], b["g"], b["mask"], b["coords"]))
            feat_t = b["ph"]
        elif kind == "sequence_cache":
            feat_hat = aligner(encoder(torch.from_numpy(cache[ii]).to(args.device)))
            feat_t = torch.from_numpy(data.ps[ii]).to(args.device)
        else:
            seqs = [data.train_seq[i] for i in ii]
            ids, mask = pad_ids(seqs); ids, mask = ids.to(args.device), mask.to(args.device)
            feat_hat = aligner(encoder(seqs=seqs, ids=ids, mask=mask))
            feat_t = torch.from_numpy(data.ps[ii]).to(args.device)
        loss = F.mse_loss(F.layer_norm(feat_hat, (768,)), F.layer_norm(feat_t, (768,))) + \
            (1 - F.cosine_similarity(feat_hat, feat_t, dim=1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()

    for epoch in range(1, args.epochs + 1):
        encoder.train(); aligner.train()
        order = rng.permutation(tr_idx)
        lf, lfe = [], []
        opt.zero_grad(set_to_none=True)
        for s in range(0, len(order), args.batch * args.accum):
            chunk = order[s:s + args.batch * args.accum]
            for a in range(0, len(chunk), args.batch):
                ii = chunk[a:a + args.batch]
                if not len(ii):
                    continue
                loss, a_fp, a_fe = forward_batch(ii, True)
                (loss / max(1, len(chunk) / args.batch)).backward()
                lf.append(float(a_fp)); lfe.append(float(a_fe))
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        if epoch % 2 == 0 or epoch == 1 or epoch == args.epochs:
            encoder.eval(); aligner.eval()
            with torch.no_grad():
                cos, mse = [], []
                for s in range(0, len(va_idx), 64):
                    ii = va_idx[s:s + 64]
                    if kind == "structure":
                        b = data.graph_batch(ii, args.device)
                        ph_hat = aligner(encoder(b["x"], b["g"], b["mask"], b["coords"]))
                        pred = mcf(ph_hat, b["ps"])
                    elif kind == "sequence_cache":
                        ph = torch.from_numpy(data.ph[ii]).to(args.device)
                        ps_hat = aligner(encoder(torch.from_numpy(cache[ii]).to(args.device)))
                        pred = mcf(ph, ps_hat)
                    else:
                        seqs = [data.train_seq[i] for i in ii]
                        ids, mask = pad_ids(seqs); ids, mask = ids.to(args.device), mask.to(args.device)
                        ph = torch.from_numpy(data.ph[ii]).to(args.device)
                        ps_hat = aligner(encoder(seqs=seqs, ids=ids, mask=mask))
                        pred = mcf(ph, ps_hat)
                    tz = fpu[torch.as_tensor(ii, dtype=torch.long).to(args.device)]
                    cos.append(F.cosine_similarity(F.normalize(pred, dim=1), F.normalize(tz, dim=1), dim=1).cpu())
                    mse.append(((F.normalize(pred, dim=1) - F.normalize(tz, dim=1)) ** 2).mean(1).cpu())
                cos = torch.cat(cos); mse = torch.cat(mse)
                val = {"fp_cos": float(cos.mean()), "fp_unit_mse": float(mse.mean())}
            rec = {"epoch": epoch, "loss_fp": float(np.mean(lf)), "loss_feat": float(np.mean(lfe)),
                   "loss": float(np.mean(lf) + args.feat_weight * np.mean(lfe)), **val,
                   "minutes": round((time.time() - t0) / 60, 2)}
            history.append(rec); print(json.dumps(rec), flush=True)
            if val["fp_cos"] > best["cos"]:
                best = {"cos": val["fp_cos"], "epoch": epoch, "val": val,
                        "state": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                        "aligner": {k: v.detach().cpu() for k, v in aligner.state_dict().items()}}
    encoder.load_state_dict(best["state"]); aligner.load_state_dict(best["aligner"])
    encoder.eval(); aligner.eval()
    with torch.no_grad():
        cos, pn, tn = [], [], []
        for s in range(0, len(va_idx), 64):
            ii = va_idx[s:s + 64]
            if kind == "structure":
                b = data.graph_batch(ii, args.device)
                ph_hat = aligner(encoder(b["x"], b["g"], b["mask"], b["coords"]))
                pred = mcf(ph_hat, b["ps"])
            elif kind == "sequence_cache":
                ph = torch.from_numpy(data.ph[ii]).to(args.device)
                ps_hat = aligner(encoder(torch.from_numpy(cache[ii]).to(args.device)))
                pred = mcf(ph, ps_hat)
            else:
                seqs = [data.train_seq[i] for i in ii]
                ids, mask = pad_ids(seqs); ids, mask = ids.to(args.device), mask.to(args.device)
                ph = torch.from_numpy(data.ph[ii]).to(args.device)
                ps_hat = aligner(encoder(seqs=seqs, ids=ids, mask=mask))
                pred = mcf(ph, ps_hat)
            tz = fpu[torch.as_tensor(ii, dtype=torch.long).to(args.device)]
            cos.append(F.cosine_similarity(F.normalize(pred, dim=1), F.normalize(tz, dim=1), dim=1).cpu())
            pn.append(pred.norm(dim=1).cpu()); tn.append(tz.norm(dim=1).cpu())
        cos = torch.cat(cos); pn = torch.cat(pn); tn = torch.cat(tn)
        calib = float((tn / pn.clamp(min=1e-6)).median())
        best["val"] = {"fp_cos": float(cos.mean()), "fp_norm_ratio_median": float((pn / tn).median()),
                       "fp_calib": calib}
    ckpt = out / f"encoder_{args.name}.pt"
    torch.save({"model": best["state"], "aligner": best["aligner"], "name": args.name, "kind": kind,
                "best_epoch": best["epoch"], "val": best["val"], "fp_calib": calib,
                "args": vars(args), "target": "E0 per-row frozen MCF F_p self-distillation",
                "history": history}, ckpt)
    report = {"checkpoint": str(ckpt), "best_epoch": best["epoch"], "val": best["val"],
              "epochs": args.epochs, "trainable_params": sum(n for _, n in trainable),
              "elapsed_s": time.time() - t0, "n_train_rows": len(tr_idx), "n_dev_rows": len(va_idx)}
    (out / f"encoder_{args.name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()




#!/usr/bin/env python3
"""Train S1-S5 pocket-molecule matching networks with group-disjoint validation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .matching_models import MatchingNet, bce_pair, info_nce
from .pairs import PairData, PairDataset, collate_pairs
from .ledger import TrainingLedger


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # rank-based AUROC, no sklearn dependency
    order = np.argsort(np.r_[pos, neg])
    ranks = np.empty_like(order); ranks[order] = np.arange(1, len(order) + 1)
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pr_auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos = (y == 1).sum()
    if pos == 0: return None
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / pos
    return float(np.trapezoid(precision, recall)) if hasattr(np, "trapezoid") else float(np.trapz(precision, recall))


def retrieval_metrics(y, s, k=1):
    y = np.asarray(y); s = np.asarray(s)
    # each positive must score above its negatives; grouped as positive/negative list
    pos = s[y == 1]; neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return None
    # simpler: fraction of positives above random negatives
    return float((pos[:, None] > neg[None, :]).mean())


@torch.no_grad()
def score_batch(model, pairs, idx, mol_idx, graph=False, device="cuda"):
    b = pairs.batch(idx, device, graph=graph)
    m = torch.from_numpy(pairs.rows.x_z[np.asarray(mol_idx)]).to(device)
    graph_b = None
    if graph:
        gb = pairs.p.graph_batch(np.asarray(mol_idx), device)  # not used; molecule is latent
        graph_b = b.get("graph")
    return model(b["seq"], m, graph_b).detach().cpu().numpy()


@torch.no_grad()
def evaluate(model, pairs, device="cuda", max_rows=0):
    model.eval()
    pos, neg, hard = pairs.fixed_eval()
    if max_rows:
        pos, neg, hard = pos[:max_rows], neg[:max_rows], hard[:max_rows]
    y, s, yh, sh = [], [], [], []
    for i, i_neg, i_hard in zip(pos, neg, hard):
        sp = score_batch(model, pairs, [i], [i], graph=model.kind == "s4", device=device)[0]
        sn = score_batch(model, pairs, [i] * len(i_neg), i_neg, graph=model.kind == "s4", device=device)
        shs = score_batch(model, pairs, [i] * len(i_hard), i_hard, graph=model.kind == "s4", device=device)
        y += [1] + [0] * len(sn); s += [sp] + sn.tolist()
        yh += [1] + [0] * len(shs); sh += [sp] + shs.tolist()
    return dict(auroc=auroc(y, s), pr_auc=pr_auc(y, s), recall_at1=retrieval_metrics(y, s),
                hard_auroc=auroc(yh, sh), hard_pr_auc=pr_auc(yh, sh),
                n_pos=len(pos), n_neg=len(s) - len(pos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["s1", "s2", "s3", "s4", "s5"])
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--out", default=str(Path.home() / "pamol-round912/checkpoints"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hard-prob", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ledger", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pairs = PairData(args.data)
    ds = PairDataset(pairs, pairs.train_idx, args.hard_prob, args.seed)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0,
                        collate_fn=collate_pairs, drop_last=True)
    model = MatchingNet(args.kind).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    ledger = TrainingLedger(args.ledger, model) if args.ledger else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(loader)))
    print(json.dumps({"kind": args.kind, "params": sum(p.numel() for p in model.parameters()),
                      "n_train": len(pairs.train_idx), "n_dev": len(pairs.dev_idx),
                      "batch": args.batch, "epochs": args.epochs}), flush=True)
    t0 = time.time(); step = 0; hist = []
    for ep in range(1, args.epochs + 1):
        model.train(); losses = []
        for pos, neg in loader:
            bpos = pairs.batch(pos, args.device, graph=args.kind == "s4")
            bneg = pairs.batch(neg, args.device, graph=args.kind == "s4")
            if args.kind in ("s1", "s5"):
                p = torch.cat([model.pocket(bpos["seq"]), model.pocket(bneg["seq"])], 0)
                m = torch.cat([model.mol(bpos["mol"]), model.mol(bneg["mol"])], 0)
                loss = info_nce(torch.nn.functional.normalize(p, dim=-1),
                                torch.nn.functional.normalize(m, dim=-1), 0.07)
            else:
                sp = model(bpos["seq"], bpos["mol"], bpos.get("graph"))
                # same pocket, wrong ligand (true hard negative) + full random mismatch
                sn_same = model(bpos["seq"], bneg["mol"], bpos.get("graph"))
                sn_rand = model(bneg["seq"], bneg["mol"], bneg.get("graph"))
                loss = bce_pair(sp, torch.cat([sn_same, sn_rand], 0))
            opt.zero_grad(set_to_none=True); loss.backward()
            if ledger is not None:
                ledger.step(step, ep, float(loss.detach()), model, opt.param_groups[0]["lr"])
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); step += 1; losses.append(float(loss.detach()))
            if args.max_steps and step >= args.max_steps:
                break
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "minutes": round((time.time() - t0) / 60, 2)}
        hist.append(rec); print(json.dumps(rec), flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    metrics = evaluate(model, pairs, args.device, max_rows=64 if args.smoke else 0)
    if ledger is not None:
        ledger.close()
    ck = {"kind": args.kind, "model": model.state_dict(), "args": vars(args), "metrics": metrics, "history": hist}
    torch.save(ck, out / f"matching_{args.kind}.pt")
    (out / f"matching_{args.kind}.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1), flush=True)


if __name__ == "__main__":
    main()




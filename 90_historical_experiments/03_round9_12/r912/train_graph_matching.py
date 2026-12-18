#!/usr/bin/env python3
"""Train graph pocket encoder with B (BCE matching) or C (InfoNCE) supervision."""
from __future__ import annotations

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from .graph_matching import GraphMatchNet
from .pairs import PairData, PairDataset, collate_pairs
from .matching_models import info_nce, bce_pair
from .ledger import TrainingLedger
from .train_matching import auroc, pr_auc


@torch.no_grad()
def evaluate(model, pairs, device="cuda"):
    model.eval()
    pos, neg, hard = pairs.fixed_eval()
    y, s, yh, sh = [], [], [], []
    for st in range(0, len(pos), 64):
        pi = pos[st:st+64]
        gp = pairs.p.graph_batch(pi, device)
        mpos = torch.from_numpy(pairs.rows.x_z[pi]).to(device)
        _, pp, mm = model(gp, mpos)
        pos_vec = mm
        for k, i in enumerate(pi):
            ni = neg[st+k]; hi = hard[st+k]
            mn = torch.from_numpy(pairs.rows.x_z[ni]).to(device)
            mh = torch.from_numpy(pairs.rows.x_z[hi]).to(device)
            if model.mode == "bce":
                sn = model.head(torch.cat([pp[k:k+1].repeat(len(ni),1), model.mol(mn)], -1))[:,0]
                shs = model.head(torch.cat([pp[k:k+1].repeat(len(hi),1), model.mol(mh)], -1))[:,0]
                sp = float(model.head(torch.cat([pp[k:k+1], pos_vec[k:k+1]], -1))[0,0])
            else:
                sn = torch.nn.functional.cosine_similarity(pp[k].repeat(len(ni),1), model.mol(mn), dim=-1)
                shs = torch.nn.functional.cosine_similarity(pp[k].repeat(len(hi),1), model.mol(mh), dim=-1)
                sp = float(torch.nn.functional.cosine_similarity(pp[k], pos_vec[k], dim=0))
            y += [1] + [0]*len(ni); s += [sp] + sn.cpu().tolist()
            yh += [1] + [0]*len(hi); sh += [sp] + shs.cpu().tolist()
    return dict(auroc=auroc(y, s), pr_auc=pr_auc(y, s), hard_auroc=auroc(yh, sh),
                hard_pr_auc=pr_auc(yh, sh), n_pos=len(pos), n_neg=len(s)-len(pos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="sage", choices=["gcn", "sage", "egnn"])
    ap.add_argument("--mode", default="nce", choices=["bce", "nce"])
    ap.add_argument("--data", default=str(Path.home()/"pamol-modlab/data"))
    ap.add_argument("--out", default=str(Path.home()/"pamol-round912/checkpoints"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ledger", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pairs = PairData(args.data)
    loader = DataLoader(PairDataset(pairs, pairs.train_idx, 0.3, args.seed), batch_size=args.batch,
                        shuffle=True, num_workers=0, collate_fn=collate_pairs, drop_last=True)
    model = GraphMatchNet(args.kind, args.mode).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ledger = TrainingLedger(args.ledger, model) if args.ledger else None
    print(json.dumps({"kind":args.kind,"mode":args.mode,"params":sum(p.numel() for p in model.parameters()),
                      "n_train":len(pairs.train_idx),"n_dev":len(pairs.dev_idx),"batch":args.batch}), flush=True)
    t0=time.time(); step=0; hist=[]
    for ep in range(1, args.epochs+1):
        model.train(); ls=[]
        for pos, neg in loader:
            gp = pairs.p.graph_batch(pos, args.device)
            gn = pairs.p.graph_batch(neg, args.device)
            mp = torch.from_numpy(pairs.rows.x_z[pos]).to(args.device)
            mn = torch.from_numpy(pairs.rows.x_z[neg]).to(args.device)
            if args.mode == "nce":
                _, pp, mm = model(gp, mp)
                _, pn, _ = model(gn, mn)
                loss = info_nce(torch.nn.functional.normalize(pp, dim=-1),
                                torch.nn.functional.normalize(torch.cat([mm, model.mol(mn)], 0), dim=-1), 0.07)
            else:
                sp, pp, _ = model(gp, mp)
                sn_same = model.head(torch.cat([pp, model.mol(mn)], -1))[:,0]
                sn_rand, _, _ = model(gn, mn)
                loss = bce_pair(sp, torch.cat([sn_same, sn_rand], 0))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            step += 1; ls.append(float(loss.detach()))
            if ledger is not None:
                ledger.step(step, ep, float(loss.detach()), model, args.lr)
            if args.max_steps and step >= args.max_steps: break
        rec={"epoch":ep,"loss":float(np.mean(ls)),"minutes":round((time.time()-t0)/60,2)}
        hist.append(rec); print(json.dumps(rec), flush=True)
        if args.max_steps and step >= args.max_steps: break
    if ledger is not None: ledger.close()
    m = evaluate(model, pairs, args.device)
    ck={"kind":args.kind,"mode":args.mode,"model":model.state_dict(),"metrics":m,"args":vars(args),"history":hist}
    torch.save(ck, out/f"encoder_{args.kind}_{args.mode}.pt")
    (out/f"encoder_{args.kind}_{args.mode}.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1), flush=True)


if __name__ == "__main__":
    main()






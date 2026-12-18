#!/usr/bin/env python3
"""Train SMILES/SELFIES autoencoders on the official-row ligand set."""
from __future__ import annotations

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .repr_data import SmilesRows, SeqDataset, collate
from .repr_models import make_ae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["lstm", "transformer", "selfies", "vae"])
    ap.add_argument("--data", default=str(Path.home()/"pamol-modlab/data"))
    ap.add_argument("--out", default=str(Path.home()/"pamol-round912/checkpoints"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--free-bits", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dk = "selfies" if args.kind == "selfies" else "char"
    rows = SmilesRows(args.data, dk, args.max_len)
    ds = SeqDataset(rows, rows.train_idx)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate, drop_last=True)
    vae = args.kind == "vae"
    model = make_ae("lstm" if vae else args.kind, rows.vocab, args.latent, vae=vae).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    print(json.dumps({"kind": args.kind, "vae": vae, "vocab": len(rows.vocab.itos),
                      "n_train": len(rows.train_idx), "n_dev": len(rows.dev_idx),
                      "n_test": len(rows.test_idx), "params": sum(p.numel() for p in model.parameters())}), flush=True)
    t0 = time.time(); step = 0; hist = []
    best = 1e9
    for ep in range(1, args.epochs + 1):
        model.train(); ls = []
        for x in dl:
            x = x.to(args.device)
            logits, mu, lv = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), ignore_index=0)
            if vae:
                kld = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(1)
                if args.free_bits > 0:
                    kld = torch.clamp(kld - args.free_bits, min=0)
                loss = loss + args.beta * kld.mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            step += 1; ls.append(float(loss.detach()))
            if args.max_steps and step >= args.max_steps: break
        # teacher-forced dev CE
        model.eval(); vl = []
        with torch.no_grad():
            vdl = DataLoader(SeqDataset(rows, rows.dev_idx), batch_size=args.batch, shuffle=False, collate_fn=collate)
            for x in vdl:
                x = x.to(args.device)
                logits, _, _ = model(x)
                vl.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), ignore_index=0)))
                if args.smoke: break
        rec = {"epoch": ep, "train_loss": float(np.mean(ls)), "dev_ce": float(np.mean(vl)),
               "minutes": round((time.time()-t0)/60, 2)}
        hist.append(rec); print(json.dumps(rec), flush=True)
        if rec["dev_ce"] < best:
            best = rec["dev_ce"]
            torch.save({"kind": args.kind, "model": model.state_dict(), "tokens": rows.vocab.itos,
                        "char_kind": dk, "args": vars(args), "dev_ce": best, "history": hist},
                       out / f"repr_{args.kind}.pt")
        if args.max_steps and step >= args.max_steps: break
    (out / f"repr_{args.kind}.json").write_text(json.dumps(hist, indent=1))
    print("DONE", best, flush=True)


if __name__ == "__main__":
    main()


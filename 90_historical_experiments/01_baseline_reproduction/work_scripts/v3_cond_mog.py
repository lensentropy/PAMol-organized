"""V3 conditional latent sampler: mixture-of-Gaussians over the inversion targets c*.

The paper's MCF regresses a single condition per pocket, which cannot represent the one-to-many
mapping from a pocket to its ligands. V3 replaces that head with a K-component mixture density over
c*, conditioned on the pocket's TAPE sequence embedding, plus an auxiliary chemistry head
(heavy atoms / LogP / QED) so the sampler can be steered toward the pocket's property range.

The generator G and the decoder stay frozen; only this sampler is trained.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
OUT = W / "v3"


class MoGConditioner(nn.Module):
    def __init__(self, in_dim=768, hidden=1024, k=8, latent=512):
        super().__init__()
        self.k = k
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.logits = nn.Linear(hidden, k)
        self.mu = nn.Linear(hidden, k * latent)
        self.logvar = nn.Linear(hidden, k * latent)
        self.props = nn.Linear(hidden, 3)          # HA / LogP / QED
        self.latent = latent

    def forward(self, x):
        h = self.trunk(x)
        return (self.logits(h),
                self.mu(h).view(-1, self.k, self.latent),
                self.logvar(h).view(-1, self.k, self.latent).clamp(-8, 4),
                self.props(h))

    def sample(self, x, n, temperature=1.0):
        logits, mu, logvar, props = self.forward(x)
        w = F.softmax(logits / temperature, dim=-1)
        idx = torch.multinomial(w[0], n, replacement=True)
        m = mu[0, idx]
        s = torch.exp(0.5 * logvar[0, idx])
        return m + s * torch.randn_like(m), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--prop-weight", type=float, default=0.1)
    ap.add_argument("--tag", default="mog")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    ad = np.load(W / "adapter_data/train.npz")
    feat_row = ad["feat_row"]
    tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
    cstar = np.load(W / "inversion/c_star_train.npy", mmap_mode="r")
    err = np.load(W / "inversion/c_star_train_err.npy")

    # property targets from the paired ligands
    import csv
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    props = np.zeros((len(rows), 3), dtype=np.float32)
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        props[i] = [m.GetNumHeavyAtoms(), Descriptors.MolLogP(m), QED.qed(m)]
    pm, ps = props.mean(0), props.std(0) + 1e-6
    props_n = (props - pm) / ps

    keep = np.flatnonzero(err < np.quantile(err, 0.95))
    rng.shuffle(keep)
    split = int(0.9 * len(keep))
    tr, va = keep[:split], keep[split:]
    print(f"train {len(tr)} | val {len(va)} | K={args.k} | device {device}", flush=True)

    X = np.asarray(tape[feat_row], dtype=np.float32)
    xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xn = (X - xm) / xs

    model = MoGConditioner(in_dim=768, k=args.k).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def batch_tensors(idx):
        x = torch.from_numpy(Xn[idx]).to(device)
        y = torch.from_numpy(np.asarray(cstar[idx], dtype=np.float32)).to(device)
        p = torch.from_numpy(props_n[idx]).to(device)
        return x, y, p

    def mog_nll(logits, mu, logvar, y):
        # y: (B, 512) -> compare against each component
        B, K, L = mu.shape
        yy = y.unsqueeze(1)
        var = torch.exp(logvar)
        comp = -0.5 * (((yy - mu) ** 2) / var + logvar + np.log(2 * np.pi)).sum(-1)   # (B,K)
        logp = F.log_softmax(logits, -1) + comp
        return -torch.logsumexp(logp, dim=-1).mean()

    hist = []
    best = {"val_nll": 1e9, "epoch": 0}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(len(tr))
        tot = nll_acc = prop_acc = 0.0
        steps = len(tr) // args.batch
        for s in range(steps):
            idx = tr[perm[s * args.batch:(s + 1) * args.batch]]
            x, y, p = batch_tensors(idx)
            logits, mu, logvar, pp = model(x)
            nll = mog_nll(logits, mu, logvar, y)
            ploss = F.mse_loss(pp, p)
            loss = nll + args.prop_weight * ploss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss)
            nll_acc += float(nll)
            prop_acc += float(ploss)
        sched.step()

        if ep % 5 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                x, y, p = batch_tensors(va[:1024])
                logits, mu, logvar, pp = model(x)
                vnll = float(mog_nll(logits, mu, logvar, y))
                vp = float(F.mse_loss(pp, p))
                # best-component cosine (how well any component explains the target)
                cos = F.cosine_similarity(mu, y.unsqueeze(1).expand_as(mu), dim=-1).max(-1).values.mean()
            model.train()
            rec = {"epoch": ep, "train": round(tot / steps, 3), "nll": round(nll_acc / steps, 3),
                   "prop": round(prop_acc / steps, 4), "val_nll": round(vnll, 3),
                   "val_prop": round(vp, 4), "val_best_cos": round(float(cos), 4),
                   "minutes": round((time.time() - t0) / 60, 1)}
            hist.append(rec)
            print(json.dumps(rec), flush=True)
            if vnll < best["val_nll"]:
                best = {"val_nll": vnll, "epoch": ep}
                OUT.mkdir(exist_ok=True)
                torch.save({"model": model.state_dict(), "k": args.k, "xm": xm, "xs": xs,
                            "pm": pm, "ps": ps, "args": vars(args), "best_epoch": ep},
                           OUT / f"{args.tag}_best.pt")

    OUT.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "k": args.k, "xm": xm, "xs": xs,
                "pm": pm, "ps": ps, "args": vars(args)}, OUT / f"{args.tag}.pt")
    (OUT / f"{args.tag}_history.json").write_text(json.dumps(hist, indent=1))
    print("saved", OUT / f"{args.tag}.pt", "| best", best)


if __name__ == "__main__":
    main()

"""Train property heads on the *generator* latent distribution (h0 from G).

train_prop_heads.py fits the DDC-encoder latents; the generator's h0 lives in a
different region, so guidance must use heads fitted on decoded h0 samples.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch import nn as _nn  # noqa: F401

from .train_prop_heads import Heads


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gen', default='/home/jiangtao/bwm-pamol/results/surr_data/gen300')
    ap.add_argument('--out', default='/home/jiangtao/bwm-pamol/checkpoints/prop_heads_h0.pt')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-3)
    args = ap.parse_args(argv)
    gen = Path(args.gen)
    mols = pd.read_csv(gen / 'molecules.csv', keep_default_na=False)
    mols['valid'] = mols['valid'].astype(str).str.lower() == 'true'
    lat = np.load(gen / 'decode' / 'latents.npy')
    if len(lat) != len(mols):
        raise ValueError(f'{len(lat)} latents vs {len(mols)} rows')
    keep = mols['valid'].to_numpy()
    cols = ['ha', 'logp', 'qed']
    y = mols.loc[keep, cols].apply(pd.to_numeric, errors='coerce').to_numpy(np.float32)
    x = lat[keep].astype(np.float32)
    ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
    x, y = x[ok], y[ok]
    print('rows', len(x), 'HA mean %.2f' % y[:, 0].mean())
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(x))
    n_val = len(x) // 10
    va, tr = perm[:n_val], perm[n_val:]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev)
    Xtr = torch.as_tensor(x[tr], device=dev); Ytr = torch.as_tensor(y[tr], device=dev)
    Xva = torch.as_tensor(x[va], device=dev); Yva = torch.as_tensor(y[va], device=dev)
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    ymu, ysd = Ytr.mean(0), Ytr.std(0).clamp_min(1e-6)
    model = Heads(x.shape[1], 512, 3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    for ep in range(args.epochs):
        model.train()
        order = torch.randperm(len(tr))
        tot = 0.0
        for i in range(0, len(tr), args.batch):
            b = order[i:i + args.batch]
            pred = model((Xtr[b] - mu) / sd)
            loss = F.mse_loss(pred, (Ytr[b] - ymu) / ysd)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        model.eval()
        with torch.no_grad():
            pv = model((Xva - mu) / sd) * ysd + ymu
        r2 = []
        for j in range(3):
            a, b = pv[:, j].cpu().numpy(), Yva[:, j].cpu().numpy()
            r2.append(1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum())
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f'epoch {ep} loss {tot/len(tr):.4f} R2 ' + ' '.join(f'{r:.3f}' for r in r2), flush=True)
    torch.save(dict(model=model.state_dict(), mu=mu.cpu(), sd=sd.cpu(), ymu=ymu.cpu(),
                    ysd=ysd.cpu(), names=cols, r2=r2), args.out)
    print('saved', args.out, [round(r, 3) for r in r2])


if __name__ == '__main__':
    raise SystemExit(main())

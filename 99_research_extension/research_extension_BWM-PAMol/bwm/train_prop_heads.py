"""Train molecule-property heads on the frozen DDC latent space.

Input: official_space/train_latents.npy (N,512) + train_rows.csv smiles.
Outputs: checkpoints/prop_heads.pt with per-property MLP heads and normalisation.

These heads are the differentiable reward terms used by guided sampling
(heavy atoms / LogP / QED), trained only on training rows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Crippen, QED, rdMolDescriptors
from torch import nn
from torch.nn import functional as F

RDLogger.DisableLog('rdApp.*')


def prop_of(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    try:
        q = QED.qed(m)
        sa = 0.0
    except Exception:
        return None
    return dict(ha=float(m.GetNumHeavyAtoms()), logp=float(Crippen.MolLogP(m)), qed=float(q))


class Heads(nn.Module):
    def __init__(self, d_in=512, width=512, n_out=3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, width), nn.SiLU(), nn.LayerNorm(width),
                                  nn.Linear(width, width), nn.SiLU())
        self.out = nn.Linear(width, n_out)

    def forward(self, h):
        return self.out(self.body(h))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='/home/jiangtao/bwm-pamol')
    ap.add_argument('--out', default='/home/jiangtao/bwm-pamol/checkpoints/prop_heads.pt')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args(argv)
    root = Path(args.root)
    rows = pd.read_csv(root / 'data/official_space/train_rows.csv', keep_default_na=False)
    lat = np.load(root / 'data/official_space/train_latents.npy')
    if lat.ndim == 3:
        lat = lat[:, 0, :]
    uniq = rows['smiles'].drop_duplicates()
    props = {}
    with rdBase.BlockLogs():
        for s in uniq:
            p = prop_of(s)
            if p is not None:
                props[s] = p
    print('unique smiles', len(uniq), 'with props', len(props))
    rows = rows[rows['smiles'].isin(props)].reset_index(drop=True)
    idx = [props[s] for s in rows['smiles']]
    y = np.array([[p['ha'], p['logp'], p['qed']] for p in idx], dtype=np.float32)
    x = lat[rows['row'].to_numpy()].astype(np.float32)
    ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
    x, y = x[ok], y[ok]
    print('train rows', len(x), 'HA mean', y[:, 0].mean().round(2))

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(x))
    n_val = len(x) // 10
    va, tr = perm[:n_val], perm[n_val:]
    dev = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print('device', dev, flush=True)
    Xtr = torch.as_tensor(x[tr], device=dev); Ytr = torch.as_tensor(y[tr], device=dev)
    Xva = torch.as_tensor(x[va], device=dev); Yva = torch.as_tensor(y[va], device=dev)
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    ymu, ysd = Ytr.mean(0), Ytr.std(0).clamp_min(1e-6)
    model = Heads(x.shape[1], 512, y.shape[1]).to(dev)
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
            tot += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            pv = model((Xva - mu) / sd) * ysd + ymu
        r2 = []
        for j in range(y.shape[1]):
            a, b = pv[:, j].cpu().numpy(), Yva[:, j].cpu().numpy()
            r2.append(1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum())
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f'epoch {ep} loss {tot/len(tr):.4f} R2 ha/logp/qed ' +
                  ' '.join(f'{r:.3f}' for r in r2), flush=True)
    torch.save(dict(model=model.state_dict(), mu=mu, sd=sd, ymu=ymu, ysd=ysd,
                    names=['ha', 'logp', 'qed'], r2=r2), args.out)
    print('saved', args.out, 'R2', [round(r, 3) for r in r2])


if __name__ == '__main__':
    raise SystemExit(main())

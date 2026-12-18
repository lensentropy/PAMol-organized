"""Train an affinity surrogate f(h, pocket) -> QVina2.1 score on generated samples.

Training data: gen_train_pockets.py latents (DDC h) + pocket features + A8 docking
labels for the *generated* molecules.  Evaluation is always by pocket split
(held-out pockets), and we report within-pocket Spearman plus the realised
top-k selection gain, because that is what the sampling pipeline needs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 3:
        return np.nan
    return spearmanr(a, b).statistic


class Surrogate(nn.Module):
    def __init__(self, d_h=512, d_p=768, width=512, depth=3, dropout=0.1):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(d_h, width), nn.SiLU(), nn.LayerNorm(width))
        self.p = nn.Sequential(nn.Linear(d_p, width), nn.SiLU(), nn.LayerNorm(width))
        self.bilinear = nn.Linear(width, width, bias=False)
        blocks = []
        for _ in range(depth):
            blocks += [nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*blocks, nn.Linear(width, 1))

    def forward(self, h, p):
        a, b = self.h(h), self.p(p)
        return self.mlp(a + b + a * torch.tanh(self.bilinear(b))).squeeze(-1)


def load_joined(gen_dir, vina_csv):
    mols = pd.read_csv(Path(gen_dir) / 'molecules.csv', keep_default_na=False)
    mols['valid'] = mols['valid'].astype(str).str.lower() == 'true'
    mols['uid'] = mols['smiles'].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()[:12])
    lat = np.load(Path(gen_dir) / 'decode' / 'latents.npy')
    if len(lat) != len(mols):
        raise ValueError(f'latents {lat.shape} vs molecules {len(mols)}')
    v = pd.read_csv(vina_csv)
    v['vina'] = pd.to_numeric(v['vina'], errors='coerce')
    v = v.dropna(subset=['vina']).drop_duplicates(['key', 'uid'])
    m = mols.merge(v[['key', 'uid', 'vina']], on=['key', 'uid'], how='inner').reset_index()
    m['lat_idx'] = m['index'] if 'index' in m else np.arange(len(m))
    return m, lat


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gen', required=True)
    ap.add_argument('--vina', required=True)
    ap.add_argument('--pocket', default='/home/jiangtao/bwm-pamol/data/adapter_data/train.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    mols = pd.read_csv(Path(args.gen) / 'molecules.csv', keep_default_na=False)
    lat_all = np.load(Path(args.gen) / 'decode' / 'latents.npy')
    mols['valid'] = mols['valid'].astype(str).str.lower() == 'true'
    mols['uid'] = mols['smiles'].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()[:12])
    with np.load(args.pocket) as z:
        pocket = z['pocket'].astype(np.float32)
    v = pd.read_csv(args.vina)
    v['vina'] = pd.to_numeric(v['vina'], errors='coerce')
    v = v.dropna(subset=['vina']).drop_duplicates(['key', 'uid'])
    mols = mols.reset_index().rename(columns={'index': 'lat_idx'})
    m = mols.merge(v[['key', 'uid', 'vina']], on=['key', 'uid'], how='inner')
    # dedupe identical (key, uid) so each physical molecule counts once
    m = m.drop_duplicates(['key', 'uid']).reset_index(drop=True)
    print('joined', len(m), 'pockets', m['key'].nunique(), 'vina mean', round(m['vina'].mean(), 3))

    keys = np.array(sorted(m['key'].unique()))
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(keys))
    n_val = max(1, int(round(len(keys) * args.val_frac)))
    val_keys = set(keys[perm[:n_val]])
    tr = m[~m['key'].isin(val_keys)].reset_index(drop=True)
    va = m[m['key'].isin(val_keys)].reset_index(drop=True)
    print('train', len(tr), tr['key'].nunique(), 'val', len(va), va['key'].nunique())

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    Xh_tr = torch.as_tensor(lat_all[tr['lat_idx'].to_numpy()], dtype=torch.float32, device=dev)
    Xp_tr = torch.as_tensor(pocket[tr['row'].to_numpy()], dtype=torch.float32, device=dev)
    y_tr = torch.as_tensor(tr['vina'].to_numpy(), dtype=torch.float32, device=dev)
    Xh_va = torch.as_tensor(lat_all[va['lat_idx'].to_numpy()], dtype=torch.float32, device=dev)
    Xp_va = torch.as_tensor(pocket[va['row'].to_numpy()], dtype=torch.float32, device=dev)
    y_va = torch.as_tensor(va['vina'].to_numpy(), dtype=torch.float32, device=dev)

    h_mu, h_sd = Xh_tr.mean(0), Xh_tr.std(0).clamp_min(1e-6)
    p_mu, p_sd = Xp_tr.mean(0), Xp_tr.std(0).clamp_min(1e-6)
    y_mu, y_sd = y_tr.mean(), y_tr.std().clamp_min(1e-6)

    def norm(z, mu, sd):
        return (z - mu) / sd

    model = Surrogate(Xh_tr.shape[1], Xp_tr.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n = len(tr)
    best = None
    for epoch in range(args.epochs):
        model.train()
        idx = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, args.batch):
            b = idx[i:i + args.batch]
            if len(b) < 8:
                continue
            pred = model(norm(Xh_tr[b], h_mu, h_sd), norm(Xp_tr[b], p_mu, p_sd))
            loss = F.huber_loss(pred, (y_tr[b] - y_mu) / y_sd, delta=0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            pv = model(norm(Xh_va, h_mu, h_sd), norm(Xp_va, p_mu, p_sd)) * y_sd + y_mu
        va_df = va.copy()
        va_df['pred'] = pv.detach().cpu().numpy()
        rhos = [spearman(g['pred'].to_numpy(), g['vina'].to_numpy()) for _, g in va_df.groupby('key')]
        rho = float(np.nanmean(rhos))
        rmse = float(np.sqrt(np.mean((va_df['pred'] - va_df['vina']) ** 2)))
        if best is None or rho > best['rho']:
            best = dict(epoch=epoch, rho=rho, rmse=rmse,
                        state={k: v.clone() for k, v in model.state_dict().items()})
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f'epoch {epoch} loss {tot/n:.4f} val_rmse {rmse:.3f} val_rho {rho:.3f}', flush=True)

    model.load_state_dict(best['state'])
    model.eval()
    with torch.no_grad():
        pv = model(norm(Xh_va, h_mu, h_sd), norm(Xp_va, p_mu, p_sd)) * y_sd + y_mu
    va_df = va.copy()
    va_df['pred'] = pv.detach().cpu().numpy()

    # realised selection gain on held-out pockets
    def topk_mean(df, k, col):
        return float(df.groupby('key')[col].apply(lambda s: s.nsmallest(min(k, len(s))).mean()).mean())

    def pred_topk_mean(df, k):
        take = df.sort_values('pred', kind='stable').groupby('key', sort=False).head(k)
        return float(take.groupby('key')['vina'].mean().mean())

    n_per = va_df.groupby('key').size()
    print('molecules/pocket', n_per.describe().to_dict())
    res = dict(best_epoch=best['epoch'], val_rho=best['rho'], val_rmse=best['rmse'])
    for k in (100, 80, 60, 40, 20, 10):
        res[f'oracle_top{k}'] = topk_mean(va_df, k, 'vina')
        res[f'pred_top{k}'] = pred_topk_mean(va_df, k)
    res['mean_all'] = float(va_df['vina'].mean())
    print(json.dumps(res, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), h_mu=h_mu, h_sd=h_sd, p_mu=p_mu, p_sd=p_sd,
                    y_mu=y_mu, y_sd=y_sd, metrics=res), args.out)
    (Path(args.out).with_suffix('.json')).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

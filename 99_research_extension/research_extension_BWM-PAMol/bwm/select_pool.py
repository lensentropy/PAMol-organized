"""Rank a candidate pool with the learned affinity surrogate and keep 100/pocket.

score = predicted_vina + w_ha * ((HA - target_ha)/6)^2 + w_qed * (0.78 - QED)_+ + ...
All weights must be chosen on training pockets, never on the official test rows.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .train_affinity_head import Surrogate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pool', required=True)
    ap.add_argument('--surrogate', required=True)
    ap.add_argument('--pocket', default='/home/jiangtao/bwm-pamol/data/adapter_data/test.npz')
    ap.add_argument('--keep', type=int, default=100)
    ap.add_argument('--w-ha', type=float, default=0.03)
    ap.add_argument('--target-ha', type=float, default=29.0)
    ap.add_argument('--w-qed', type=float, default=0.5)
    ap.add_argument('--min-qed', type=float, default=0.70)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    pool = Path(args.pool)
    mols = pd.read_csv(pool / 'pool_molecules.csv', keep_default_na=False)
    lat = np.load(pool / 'pool_latents.npy')
    rows = np.load(pool / 'pool_rows.npy')
    if len(mols) != len(lat) or len(lat) != len(rows):
        raise ValueError('pool files disagree on size')
    mols['row'] = rows
    with np.load(args.pocket) as z:
        pocket_all = z['pocket'].astype(np.float32)

    ck = torch.load(args.surrogate, map_location='cpu', weights_only=False)
    model = Surrogate()
    model.load_state_dict(ck['model'])
    model.eval()
    h_mu, h_sd = ck['h_mu'], ck['h_sd']
    p_mu, p_sd = ck['p_mu'], ck['p_sd']
    y_mu, y_sd = ck['y_mu'], ck['y_sd']
    with torch.no_grad():
        pred = model((torch.as_tensor(lat, dtype=torch.float32) - h_mu) / h_sd,
                     (torch.as_tensor(pocket_all[rows], dtype=torch.float32) - p_mu) / p_sd)
        pred = (pred * y_sd + y_mu).numpy()
    mols['pred_vina'] = pred
    for c in ('ha', 'qed', 'logp', 'sa'):
        mols[c] = pd.to_numeric(mols[c], errors='coerce')
    mols['valid'] = mols['valid'].astype(str).str.lower() == 'true'

    pen = np.zeros(len(mols))
    pen += args.w_ha * ((mols['ha'].fillna(25) - args.target_ha) / 6.0) ** 2
    pen += args.w_qed * np.clip(args.min_qed - mols['qed'].fillna(0.0), 0, None)
    mols['score'] = mols['pred_vina'] + pen

    keep = []
    for row, g in mols.groupby('row', sort=True):
        g = g.sort_values('score', kind='stable')
        keep.append(g.head(args.keep))
    out = pd.concat(keep, ignore_index=True)
    out['uid'] = out['smiles'].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()[:12])
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / 'molecules.csv', index=False)
    meta = dict(rows=int(out['row'].nunique()), kept=len(out), keep=args.keep,
                w_ha=args.w_ha, target_ha=args.target_ha, w_qed=args.w_qed, min_qed=args.min_qed,
                pred_mean=float(out['pred_vina'].mean()), ha_mean=float(out['ha'].mean()),
                qed_mean=float(out['qed'].mean()), logp_mean=float(out['logp'].mean()))
    (dst / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()

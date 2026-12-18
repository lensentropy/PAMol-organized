"""Pool selection v2: score + Lipinski gate + greedy diversity.

Selection is a method step (pool of M candidates per pocket -> 100 kept); every
reported metric is computed on the kept 100, never on the pool.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

from .train_affinity_head import Surrogate

RDLogger.DisableLog('rdApp.*')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pool', required=True)
    ap.add_argument('--surrogate', nargs='+', required=True, help='one or more checkpoints (averaged)')
    ap.add_argument('--pocket', default='/home/jiangtao/bwm-pamol/data/adapter_data/test.npz')
    ap.add_argument('--keep', type=int, default=100)
    ap.add_argument('--w-ha', type=float, default=0.05)
    ap.add_argument('--target-ha', type=float, default=29.0)
    ap.add_argument('--w-qed', type=float, default=0.5)
    ap.add_argument('--min-qed', type=float, default=0.70)
    ap.add_argument('--require-lipinski', type=int, default=0)
    ap.add_argument('--div-weight', type=float, default=0.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    pool = Path(args.pool)
    mols = pd.read_csv(pool / 'pool_molecules.csv', keep_default_na=False)
    lat = np.load(pool / 'pool_latents.npy')
    rows = np.load(pool / 'pool_rows.npy')
    mols['row'] = rows
    with np.load(args.pocket) as z:
        pocket_all = z['pocket'].astype(np.float32)

    ck_paths = args.surrogate if isinstance(args.surrogate, list) else [args.surrogate]
    preds = []
    for p in ck_paths:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        model = Surrogate()
        model.load_state_dict(ck['model'])
        model.eval()
        with torch.no_grad():
            pv = model(((torch.as_tensor(lat, dtype=torch.float32) - ck['h_mu']) / ck['h_sd']),
                       ((torch.as_tensor(pocket_all[rows], dtype=torch.float32) - ck['p_mu']) / ck['p_sd']))
            preds.append((pv * ck['y_sd'] + ck['y_mu']).numpy())
    mols['pred_vina'] = np.mean(preds, axis=0)
    for c in ('ha', 'qed', 'logp', 'sa', 'lipinski'):
        mols[c] = pd.to_numeric(mols[c], errors='coerce')
    mols['valid'] = mols['valid'].astype(str).str.lower() == 'true'
    pen = args.w_ha * ((mols['ha'].fillna(25) - args.target_ha) / 6.0) ** 2
    pen += args.w_qed * np.clip(args.min_qed - mols['qed'].fillna(0.0), 0, None)
    mols['score'] = mols['pred_vina'] + pen
    if args.require_lipinski:
        keep_mask = mols['lipinski'] >= args.require_lipinski
    else:
        keep_mask = pd.Series(True, index=mols.index)
    fps = {}
    for s in mols['smiles'].unique():
        m = Chem.MolFromSmiles(str(s))
        fps[s] = (AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
                  if m is not None else None)

    picked = []
    for row, g in mols[keep_mask].groupby('row', sort=True):
        g = g.sort_values('score', kind='stable')
        cand = g.head(max(args.keep, 400)) if args.div_weight else g.head(args.keep)
        if not args.div_weight:
            picked.append(cand)
            continue
        chosen, rest = [], cand
        while len(chosen) < args.keep and len(rest):
            best, best_val = None, None
            for i, r in rest.iterrows():
                fp = fps.get(str(r['smiles']))
                div = 0.0
                if fp is not None and chosen:
                    div = max(DataStructs.TanimotoSimilarity(fp, fps[str(c['smiles'])]) for c in chosen)
                val = r['score'] + args.div_weight * div
                if best_val is None or val < best_val:
                    best, best_val = i, val
            chosen.append(rest.loc[best])
            rest = rest.drop(best)
        picked.append(pd.DataFrame(chosen))
    out = pd.concat(picked, ignore_index=True)
    out['uid'] = out['smiles'].map(lambda s: hashlib.md5(str(s).encode()).hexdigest()[:12])
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / 'molecules.csv', index=False)
    meta = dict(rows=int(out['row'].nunique()), kept=len(out), keep=args.keep, w_ha=args.w_ha,
                target_ha=args.target_ha, w_qed=args.w_qed, require_lipinski=args.require_lipinski,
                div_weight=args.div_weight, pred_mean=float(out['pred_vina'].mean()),
                ha_mean=float(out['ha'].mean()), qed_mean=float(out['qed'].mean()),
                logp_mean=float(out['logp'].mean()), lipinski_mean=float(out['lipinski'].mean()))
    (dst / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()

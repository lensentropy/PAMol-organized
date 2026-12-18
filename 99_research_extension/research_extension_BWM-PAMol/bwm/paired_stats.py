"""Pocket-level paired bootstrap for the BWM-PAMol result JSONs.

Reads only the small result snapshots (no molecules/latents), aligns the same
pocket keys across arms, and reports mean paired differences with a 95%
percentile bootstrap CI plus win/loss counts. This is a pocket-level CI, not a
training-seed CI; it does not replace 3-seed replication.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ('validity', 'qed', 'uniqueness', 'novelty', 'diversity', 'mmd2')


def per_pocket_table(result, arm):
    arm = result['arms'][arm]
    out = {}
    for key, rec in arm['per_pocket'].items():
        mol = rec.get('molecular') or rec.get('decoded') or {}
        lat = rec.get('latent') or {}
        row = {m: mol.get(m) for m in METRICS[:-1]}
        row['mmd2'] = lat.get('mmd2')
        out[key] = row
    return out


def paired(a, b, metric, rng, n_boot=20000):
    keys = [k for k in a if k in b and a[k].get(metric) is not None and b[k].get(metric) is not None]
    if len(keys) < 2:
        return None
    va = np.asarray([a[k][metric] for k in keys], float)
    vb = np.asarray([b[k][metric] for k in keys], float)
    d = va - vb
    boots = np.empty(n_boot)
    n = len(d)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = d[idx].mean()
    return dict(n=n, mean=float(d.mean()), ci_low=float(np.quantile(boots, .025)),
                ci_high=float(np.quantile(boots, .975)), wins=int((d > 0).sum()),
                losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                pockets=keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', default='BWM_PAMol/results')
    ap.add_argument('--out', default='BWM_PAMol/results/paired_bootstrap.json')
    args = ap.parse_args()
    root = Path(args.results)
    rng = np.random.default_rng(0)
    specs = [
        ('dev_scale005b', '4', '0'), ('dev_scale005b', '1', '0'), ('dev_scale005b', '8', '0'),
        ('dev_scale010', '4', '0'), ('dev_scale010', '8', '0'),
        ('dev_scale015', '4', '0'),
        ('final_test_scale005', '4', '0'), ('final_test_scale010', '4', '0'),
    ]
    report = {}
    for name, arm, base in specs:
        path = root / name / 'results.json'
        if not path.is_file():
            continue
        r = json.load(open(path))
        a, b = per_pocket_table(r, arm), per_pocket_table(r, base)
        entry = {}
        for m in METRICS:
            x = paired(a, b, m, rng)
            if x:
                entry[m] = {k: v for k, v in x.items() if k != 'pockets'}
        report[f'{name}:{arm}_vs_{base}'] = entry

    # WM/MPC metrics use the same per_pocket schema under "decoded".
    for name, arm, base in (('wm_mpc', 'C_greedy', 'A_hold'),
                            ('wm_mpc', 'D_ensemble', 'A_hold'),
                            ('wm_mpc', 'E_cvar', 'A_hold'),
                            ('wm_distill/dev', 'distilled', 'hold'),
                            ('wm_distill/dev', 'distilled', 'pre_distill')):
        path = root / name / 'results.json'
        if not path.is_file():
            continue
        r = json.load(open(path))
        a, b = per_pocket_table(r, arm), per_pocket_table(r, base)
        entry = {}
        for m in METRICS:
            x = paired(a, b, m, rng)
            if x:
                entry[m] = {k: v for k, v in x.items() if k != 'pockets'}
        report[f'{name}:{arm}_vs_{base}'] = entry

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    for key, metrics in report.items():
        print(key)
        for m, s in metrics.items():
            print(f"  {m:11s} {s['mean']:+.4f} [{s['ci_low']:+.4f},{s['ci_high']:+.4f}] "
                  f"n={s['n']} W/L={s['wins']}/{s['losses']}")
    print('wrote', out)


if __name__ == '__main__':
    main()

"""Aggregate seed-level test metrics for the Phase 1 scale-0.05 arm.

Reads only the small results JSONs; reports mean ± sample std across seeds and
per-seed paired differences vs the 0-step arm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = ('validity', 'qed', 'uniqueness', 'novelty', 'diversity', 'mmd2', 'qed_per_attempt')


def read(path, arm):
    r = json.loads(Path(path).read_text())
    mol = r['arms'][str(arm)]['aggregate']['molecular']
    lat = r['arms'][str(arm)]['aggregate']['latent']
    return {m: mol.get(m) for m in METRICS if m != 'mmd2'} | {'mmd2': lat.get('mmd2')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', default='BWM_PAMol/results')
    ap.add_argument('--out', default='BWM_PAMol/results/seed_stats_scale005.json')
    args = ap.parse_args()
    root = Path(args.results)
    runs = ['final_test_scale005', 'final_test_s1_scale005', 'final_test_s2_scale005']
    runs = [r for r in runs if (root / r / 'results.json').is_file()]
    base = [read(root / r / 'results.json', 0) for r in runs]
    arm4 = [read(root / r / 'results.json', 4) for r in runs]
    out = {'seeds': runs, 'n_seeds': len(runs), 'arm': 'scale005_steps4'}
    for label, rows in (('baseline_steps0', base), ('scale005_steps4', arm4)):
        out[label] = {}
        for m in METRICS:
            vals = np.asarray([r[m] for r in rows if r.get(m) is not None], float)
            out[label][m] = {'mean': float(vals.mean()), 'std': float(vals.std(ddof=1)) if len(vals) > 1 else None,
                             'values': vals.tolist()}
    out['delta_vs_baseline'] = {}
    for m in METRICS:
        d = np.asarray([a[m] - b[m] for a, b in zip(arm4, base) if a.get(m) is not None and b.get(m) is not None], float)
        out['delta_vs_baseline'][m] = {'mean': float(d.mean()),
                                       'std': float(d.std(ddof=1)) if len(d) > 1 else None,
                                       'values': d.tolist()}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

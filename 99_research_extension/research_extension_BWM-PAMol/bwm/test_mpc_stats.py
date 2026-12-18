"""Pocket-level paired bootstrap for the official-47 test MPC arms."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ('A_hold', 'B_random', 'C_greedy', 'D_ensemble', 'E_cvar', 'G_distilled')
METRICS = ('validity', 'qed', 'joint', 'uniqueness')


def main():
    root = Path('/root/autodl-tmp/BWM_PAMol/results/wm_mpc_test')
    r = json.loads((root / 'results.json').read_text())
    per = {}
    for arm in ARMS:
        d = pd.read_csv(root / arm / 'molecules.csv', keep_default_na=False)
        d['valid'] = d['valid'].astype(str).str.lower() == 'true'
        d['qed'] = pd.to_numeric(d['qed'], errors='coerce')
        d['joint'] = d['valid'] & (d['qed'] >= .75)
        g = d.groupby('pocket_id').agg(validity=('valid', 'mean'), qed=('qed', 'mean'),
                                       joint=('joint', 'mean'))
        per[arm] = g
    # Uniqueness is not needed for the main paired conclusion; keep the JSON small.
    rng = np.random.default_rng(0)

    def paired(arm, metric):
        keys = sorted(set(per[arm].index) & set(per['A_hold'].index))
        x = per[arm].loc[keys, metric].to_numpy(float) - per['A_hold'].loc[keys, metric].to_numpy(float)
        boot = np.asarray([x[rng.integers(0, len(x), len(x))].mean() for _ in range(20000)])
        return dict(n=len(keys), mean=float(x.mean()), ci_low=float(np.quantile(boot, .025)),
                    ci_high=float(np.quantile(boot, .975)), wins=int((x > 0).sum()),
                    losses=int((x < 0).sum()))

    out = {arm: {m: paired(arm, m) for m in ('validity', 'qed', 'joint')}
           for arm in ARMS if arm != 'A_hold'}
    out['_baseline'] = {m: float(per['A_hold'][m].mean()) for m in ('validity', 'qed', 'joint')}
    out['_n_pockets'] = int(len(per['A_hold']))
    (root / 'paired_stats.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

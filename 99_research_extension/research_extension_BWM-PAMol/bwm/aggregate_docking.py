"""Aggregate the fixed A8 Vina 1.1.2 test subset into binding metrics.

Generic over arm tags. Reports:
  * planned / prepared / docked / failed denominators,
  * conditional Vina / DeltaVina / HighAff on docked molecules,
  * HighAff-attempt with preparation+docking failures in the denominator,
  * pocket-level paired bootstrap for A5/A10 vs A0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_results(path):
    rows = []
    for f in sorted(Path(path).glob('*.json')):
        try:
            rows.append(json.loads(f.read_text()))
        except Exception:
            continue
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--results', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--planned-per-pocket', type=int, default=12)
    ap.add_argument('--baseline', default='A0_baseline')
    ap.add_argument('--arms', default='A0_baseline,A5_scale005,A10_scale010')
    args = ap.parse_args()
    meta = json.loads(Path(args.meta).read_text())
    pockets = {str(k): v for k, v in meta['pockets'].items()}
    jobs = {}
    with open(args.jobs) as fh:
        for j in map(json.loads, fh):
            jobs[j['out']] = j
    rows = load_results(args.results)
    for r in rows:
        j = jobs.get(r.get('out'))
        if j:
            # dock_one writes tag="local" unless the job carries a tag; the MPC
            # package stores the arm in "arm", so prefer the job metadata.
            r['tag'] = j.get('arm') or j.get('tag') or r.get('tag')
            r['pocket'] = j.get('pocket', r.get('pocket'))
    arm_names = [a for a in args.arms.split(',') if a]
    arm_pockets = {a: {} for a in arm_names}
    for r in rows:
        arm = r.get('tag')
        if arm not in arm_pockets:
            continue
        p = str(r.get('pocket'))
        rec = arm_pockets[arm].setdefault(p, {'n_jobs': 0, 'docked': 0, 'failed': 0, 'vina': []})
        rec['n_jobs'] += 1
        v = r.get('vina')
        if v is None or not np.isfinite(v):
            rec['failed'] += 1
        else:
            rec['docked'] += 1
            rec['vina'].append(float(v))
    planned = args.planned_per_pocket
    out = {}
    for arm, ps in arm_pockets.items():
        recs = {}
        for p, rec in ps.items():
            ref = pockets[p]['ref']
            v = np.asarray(rec['vina'], float)
            recs[p] = dict(planned=planned, n_jobs=rec['n_jobs'], docked=rec['docked'],
                           failed=rec['failed'], missing=planned - rec['n_jobs'], ref=ref,
                           vina_mean=float(v.mean()) if len(v) else None,
                           delta=float((v - ref).mean()) if len(v) else None,
                           high_aff=float((v < ref).mean()) if len(v) else None,
                           high_aff_attempt=float((v < ref).sum() / planned))
        out[arm] = recs
    summary = {}
    for arm, recs in out.items():
        vals = list(recs.values())
        summary[arm] = dict(
            n_pockets=len(vals),
            planned=sum(v['planned'] for v in vals),
            n_jobs=sum(v['n_jobs'] for v in vals),
            docked=sum(v['docked'] for v in vals),
            dock_failed=sum(v['failed'] for v in vals),
            prep_missing=sum(v['missing'] for v in vals),
            vina_mean=float(np.mean([v['vina_mean'] for v in vals if v['vina_mean'] is not None])),
            delta_mean=float(np.mean([v['delta'] for v in vals if v['delta'] is not None])),
            high_aff=float(np.mean([v['high_aff'] for v in vals if v['high_aff'] is not None])),
            high_aff_attempt=float(np.mean([v['high_aff_attempt'] for v in vals])),
        )
    rng = np.random.default_rng(0)

    def paired(a, b, key, n_boot=20000):
        keys = [k for k in out[a] if k in out[b] and out[a][k][key] is not None and out[b][k][key] is not None]
        if len(keys) < 2:
            return None
        x = np.asarray([out[a][k][key] for k in keys], float) - np.asarray([out[b][k][key] for k in keys], float)
        boot = np.asarray([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
        return dict(n=len(keys), mean=float(x.mean()), ci_low=float(np.quantile(boot, .025)),
                    ci_high=float(np.quantile(boot, .975)), wins=int((x > 0).sum()),
                    losses=int((x < 0).sum()))

    contrasts = {}
    for arm in arm_names:
        if arm == args.baseline:
            continue
        contrasts[f'{arm}_vs_{args.baseline}'] = {k: paired(arm, args.baseline, k)
                                                   for k in ('vina_mean', 'delta', 'high_aff', 'high_aff_attempt')}
    report = dict(engine='AutoDock Vina 1.1.2',
                  protocol='official-47 local box, exhaustiveness 8, seed 0, cpu 1; reference Vina from data/docking/reference_docking.json',
                  selection=meta.get('protocol'), planned_per_pocket=planned, arms=summary,
                  contrasts=contrasts, denominator='planned includes preparation failures; dock_failed separate')
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()

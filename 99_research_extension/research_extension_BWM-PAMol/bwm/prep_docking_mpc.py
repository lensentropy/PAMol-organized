"""Prepare the official-47 docking subset for the test-split MPC/student arms.

Reads `results/wm_mpc_test/<arm>/molecules.csv` and the pocket-key order from
`paired_starts.npz`, keeps the first `--limit` attempts per pocket, prepares
Meeko PDBQTs, and writes A8 jobs against the official-47 receptors/boxes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .prep_docking import ligand_pdbqt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='/root/autodl-tmp/BWM_PAMol')
    ap.add_argument('--results', default='results/wm_mpc_test')
    ap.add_argument('--arms', default='A_hold,C_greedy,D_ensemble,E_cvar,G_distilled')
    ap.add_argument('--keys', default='results/wm_mpc_test/paired_starts.npz')
    ap.add_argument('--limit', type=int, default=12)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--exh', type=int, default=8)
    ap.add_argument('--out', default='/root/autodl-tmp/BWM_PAMol/data/docking_bwm_mpc')
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    (out / 'ligands').mkdir(parents=True, exist_ok=True)
    keys = np.load(root / args.keys)['pocket_keys'].astype(str).tolist()
    ref = json.loads((root / 'data/docking/reference_docking.json').read_text())
    by_key = {v['key']: v for v in ref.values()}
    pockets, manifest, tasks = {}, [], []
    for arm in [a for a in args.arms.split(',') if a]:
        df = pd.read_csv(root / args.results / arm / 'molecules.csv', keep_default_na=False)
        df = df[(df['attempt'] < args.limit) & (df['valid'].astype(str).str.lower() == 'true')]
        for r in df.itertuples(index=False):
            pid = int(r.pocket_id)
            key = keys[pid]
            rec = by_key[key]
            row = int(rec['row'])
            if row not in pockets:
                pockets[row] = dict(key=key, ref=float(rec['ref_vina']),
                                    center=rec['box_center'], size=rec['box_size'],
                                    receptor=f'/publicfs01/fs1-a8/home/a8s000792/dock/receptors/{row:02d}_{key}.pdbqt')
            smi = str(r.smiles)
            h = hashlib.md5(smi.encode()).hexdigest()[:12]
            lig = out / 'ligands' / f'{h}.pdbqt'
            tasks.append((smi, lig))
            manifest.append(dict(arm=arm, pocket=row, key=key, attempt=int(r.attempt), smiles=smi,
                                 ligand=f'ligands/{h}.pdbqt', receptor=pockets[row]['receptor'],
                                 center=pockets[row]['center'], size=pockets[row]['size'], exh=args.exh))
    print('molecules', len(manifest), 'unique ligands', len({t[1] for t in tasks}), 'pockets', len(pockets), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        ok = list(ex.map(lambda t: ligand_pdbqt(*t), tasks))
    have = {t[1].name for t, good in zip(tasks, ok) if good}
    jobs = []
    for rec in manifest:
        if Path(rec['ligand']).name not in have:
            continue
        jobs.append(dict(rec, out=f'out/{rec["arm"]}_{len(jobs):06d}.pdbqt'))
    with open(out / 'jobs.jsonl', 'w', encoding='utf-8') as fh:
        for j in jobs:
            fh.write(json.dumps(j) + '\n')
    meta = dict(n_jobs=len(jobs), limit=args.limit, exhaustiveness=args.exh,
                arms=args.arms.split(','), pockets={str(k): v for k, v in pockets.items()},
                protocol='AutoDock Vina 1.1.2; official-47 boxes; exhaustiveness 8; seed 0; cpu 1; '
                         'reference Vina from data/docking/reference_docking.json')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('prepared', len(have), 'failed', len(tasks) - len(have), 'jobs', len(jobs), flush=True)


if __name__ == '__main__':
    main()

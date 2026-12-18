"""Prepare the official-47 test-set docking subset (A8 Vina 1.1.2).

Three arms are compared on exactly the same pockets and the same first 12
attempts per pocket:
  A0 = retrieval baseline (scale005 steps_0)
  A5 = safe refiner (scale005 steps_4)
  A10 = middle refiner (scale010 steps_4)

Reference Vina 1.1.2 values and boxes come from data/docking/reference_docking.json;
the A8 receptors are the matching 00_..46_ PDBQTs. Reference ligands are also
re-docked as a same-engine sanity check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .prep_docking import ligand_pdbqt

ARMS = [
    ('A0_baseline', 'results/final_test_scale005/steps_0'),
    ('A5_scale005', 'results/final_test_scale005/steps_4'),
    ('A10_scale010', 'results/final_test_scale010/steps_4'),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default='/root/autodl-tmp/BWM_PAMol')
    ap.add_argument('--limit', type=int, default=12)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--exh', type=int, default=8)
    ap.add_argument('--out', default='/root/autodl-tmp/BWM_PAMol/data/docking_bwm_test')
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    (out / 'ligands').mkdir(parents=True, exist_ok=True)
    ref = json.loads((root / 'data/docking/reference_docking.json').read_text())
    by_key = {v['key']: v for v in ref.values()}
    pockets, manifest, tasks = {}, [], []
    for arm, rel in ARMS:
        arm_root = (root / rel).parent
        res = json.loads((arm_root / 'results.json').read_text())
        pinfo = res['meta']['pocket_index']
        df = pd.read_csv(root / rel / 'molecules.csv', keep_default_na=False)
        pid_col = 'pocket_id' if 'pocket_id' in df.columns else 'pocket_index'
        att_col = 'attempt' if 'attempt' in df.columns else 'attempt_index'
        df = df[(df[att_col] < args.limit) & (df['valid'].astype(str).str.lower() == 'true')]
        for r in df.itertuples(index=False):
            pid = int(getattr(r, pid_col))
            key = pinfo[pid]['key']
            rec = by_key[key]
            row = rec['row']
            if row not in pockets:
                pockets[row] = dict(key=key, ref=float(rec['ref_vina']),
                                    center=rec['box_center'], size=rec['box_size'],
                                    receptor=f'/publicfs01/fs1-a8/home/a8s000792/dock/receptors/{row:02d}_{key}.pdbqt')
            smi = str(r.smiles)
            h = __import__('hashlib').md5(smi.encode()).hexdigest()[:12]
            lig = out / 'ligands' / f'{h}.pdbqt'
            tasks.append((smi, lig))
            manifest.append(dict(arm=arm, pocket=row, key=key, attempt=int(getattr(r, att_col)), smiles=smi,
                                 ligand=f'ligands/{h}.pdbqt', receptor=pockets[row]['receptor'],
                                 center=pockets[row]['center'], size=pockets[row]['size'], exh=args.exh))
    # Reference ligands: same receptor/box/engine sanity check.
    for row, rec in pockets.items():
        src = root / 'data/docking' / f'{row:02d}_{rec["key"]}' / 'reference.pdbqt'
        if not src.is_file():
            print('missing reference', src, flush=True)
            continue
        dst = out / 'ligands' / f'ref_{row:02d}.pdbqt'
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
        manifest.append(dict(arm='ref', pocket=row, key=rec['key'], attempt=-1, smiles='',
                             ligand=f'ligands/{dst.name}', receptor=rec['receptor'],
                             center=rec['center'], size=rec['size'], exh=args.exh))
    print('molecules', len(manifest) - len(pockets), 'refs', len(pockets), flush=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        ok = list(ex.map(lambda t: ligand_pdbqt(*t), tasks))
    have = {t[1].name for t, good in zip(tasks, ok) if good}
    jobs = []
    for rec in manifest:
        if Path(rec['ligand']).name not in have:
            continue
        jobs.append(dict(rec, out=f'out/{rec["arm"]}_{len(jobs):06d}.pdbqt', tag=rec['arm']))
    with open(out / 'jobs.jsonl', 'w', encoding='utf-8') as fh:
        for j in jobs:
            fh.write(json.dumps(j) + '\n')
    meta = dict(n_jobs=len(jobs), limit=args.limit, exhaustiveness=args.exh,
                pockets={str(k): v for k, v in pockets.items()},
                protocol='AutoDock Vina 1.1.2; official-47 boxes; exhaustiveness 8; seed 0; cpu 1; '
                         'reference Vina from data/docking/reference_docking.json and refs re-docked')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('prepared', len(have), 'failed', len(tasks) - len(have), 'jobs', len(jobs), flush=True)


if __name__ == '__main__':
    main()

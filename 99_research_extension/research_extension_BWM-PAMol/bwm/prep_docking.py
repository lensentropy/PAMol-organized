"""Prepare a fixed, pre-registered docking subset from decoded MPC molecules.

For each arm and dev pocket, take attempts 0..limit-1 (the same h0/z stream across
arms), skip invalid SMILES, embed with RDKit + Meeko, and write a JSONL manifest
for the A8 Vina 1.1.2 array runner. No score-based selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy

RDLogger.DisableLog('rdApp.*')


def ligand_pdbqt(smi, dest):
    if dest.exists():
        return True
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None or m.GetNumHeavyAtoms() > 60:
        return False
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
        return False
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=150)
    except Exception:
        pass
    try:
        prep = MoleculePreparation()
        setups = prep.prepare(m)
        if not setups:
            return False
        text, ok, err = PDBQTWriterLegacy.write_string(setups[0])
        if not ok:
            return False
        dest.write_text(text)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', default='/root/autodl-tmp/BWM_PAMol/results/wm_mpc')
    ap.add_argument('--starts', default='/root/autodl-tmp/BWM_PAMol/results/wm_mpc/paired_starts.npz')
    ap.add_argument('--dev-index', default='/root/autodl-tmp/BWM_PAMol/data/dev_docking/index.json')
    ap.add_argument('--data', default='/root/autodl-tmp/BWM_PAMol/data/dev_docking')
    ap.add_argument('--out', default='/root/autodl-tmp/BWM_PAMol/data/docking_bwm')
    ap.add_argument('--arms', default='A_hold,B_random,C_greedy,D_ensemble,E_cvar')
    ap.add_argument('--limit', type=int, default=12)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--exh', type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    (out / 'ligands').mkdir(parents=True, exist_ok=True)
    (out / 'receptors').mkdir(parents=True, exist_ok=True)
    d = np.load(args.starts, allow_pickle=True)
    target_row = np.asarray(d['target_row'], dtype=int)
    pocket_keys = [str(x) for x in d['pocket_keys']]
    idx = json.loads(Path(args.dev_index).read_text())
    rows = {}
    for pid, key in enumerate(pocket_keys):
        row_ids = np.flatnonzero(np.asarray(d['pocket_id']) == pid)
        if not len(row_ids):
            raise ValueError(f'no starts for pocket {key}')
        row = int(target_row[row_ids[0]])
        rec = idx.get(str(row))
        if rec is None:
            raise ValueError(f'dev docking index missing row {row} for pocket {key}')
        src = Path(rec['receptor_pdbqt'])
        # The transferred copy lives under data/dev_docking/{row:06d}/receptor.pdbqt.
        local = Path(args.data) / f'{row:06d}' / 'receptor.pdbqt'
        if not local.is_file():
            raise FileNotFoundError(local)
        dst = out / 'receptors' / f'{row:06d}.pdbqt'
        if not dst.exists():
            dst.write_bytes(local.read_bytes())
        rows[pid] = dict(key=key, row=row, receptor=f'receptors/{row:06d}.pdbqt',
                         center=rec['box'][:3], size=rec['box'][3:], ref=float(rec['ref_vina']))

    tasks, manifest = [], []
    for arm in args.arms.split(','):
        f = Path(args.results) / arm / 'molecules.csv'
        if not f.is_file():
            print('skip', arm, f)
            continue
        df = pd.read_csv(f, keep_default_na=False)
        df = df[(df['attempt'] < args.limit) & (df['valid'].astype(str).str.lower() == 'true')]
        for r in df.itertuples(index=False):
            pid = int(r.pocket_id)
            if pid not in rows:
                continue
            smi = str(r.smiles)
            h = hashlib.md5(smi.encode()).hexdigest()[:12]
            dest = out / 'ligands' / f'{h}.pdbqt'
            tasks.append((smi, dest))
            manifest.append(dict(arm=arm, pocket=pid, row=rows[pid]['row'], key=rows[pid]['key'],
                                 attempt=int(r.attempt), smiles=smi,
                                 ligand=f'ligands/{h}.pdbqt', receptor=rows[pid]['receptor'],
                                 center=rows[pid]['center'], size=rows[pid]['size'],
                                 ref=rows[pid]['ref'], exh=args.exh))
    print('molecules', len(manifest), 'unique ligands', len({t[1] for t in tasks}), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        ok = list(ex.map(lambda t: ligand_pdbqt(*t), tasks))
    have = {t[1].name for t, good in zip(tasks, ok) if good}
    print('prepared', len(have), 'failed', len(tasks) - len(have), flush=True)
    jobs = []
    for rec in manifest:
        if Path(rec['ligand']).name not in have:
            continue
        jobs.append(dict(rec, out=f'out/{rec["arm"]}_{len(jobs):06d}.pdbqt', tag=rec['arm']))
    with open(out / 'jobs.jsonl', 'w', encoding='utf-8') as fh:
        for j in jobs:
            fh.write(json.dumps(j) + '\n')
    meta = dict(n_jobs=len(jobs), n_molecules=len(manifest), limit=args.limit,
                arms=args.arms.split(','), exhaustiveness=args.exh,
                pockets={str(k): v for k, v in rows.items()}, selection='first N attempts per pocket, valid only')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('wrote', out / 'jobs.jsonl', 'n_jobs', len(jobs))


if __name__ == '__main__':
    main()

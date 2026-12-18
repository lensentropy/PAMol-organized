"""Prepare a self-consistent local-box Vina subset for the 20 MPC/dev pockets.

The prebuilt dev_docking index covers a different 20-pocket subset, so this
script rebuilds receptors (obabel -xr), boxes (reference-ligand range + 10 Å
per side, min 20 Å), reference ligands (Meeko from the holo SDF, preserving
coordinates) and the first 12 valid attempts of each MPC arm. Reference Vina is
re-docked with the same engine/box, so DeltaVina is internally comparable.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy

from .prep_docking import ligand_pdbqt


def ref_pdbqt(sdf, dest):
    if dest.exists():
        return True
    m = Chem.MolFromMolFile(str(sdf), removeHs=False, sanitize=True)
    if m is None:
        return False
    try:
        m = Chem.AddHs(m, addCoords=True)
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
    ap.add_argument('--root', default='/root/autodl-tmp/BWM_PAMol')
    ap.add_argument('--results', default='/root/autodl-tmp/BWM_PAMol/results/wm_mpc')
    ap.add_argument('--arms', default='A_hold,B_random,C_greedy,D_ensemble,E_cvar')
    ap.add_argument('--limit', type=int, default=12)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--exh', type=int, default=8)
    ap.add_argument('--obabel', default='/root/autodl-tmp/envs/drugclip/bin/obabel')
    ap.add_argument('--out', default='/root/autodl-tmp/BWM_PAMol/data/docking_bwm_eval')
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    (out / 'ligands').mkdir(parents=True, exist_ok=True)
    (out / 'receptors').mkdir(parents=True, exist_ok=True)

    d = np.load(root / 'results/wm_mpc/paired_starts.npz', allow_pickle=True)
    pids = np.asarray(d['pocket_id'])
    rows = list(csv.DictReader(open(root / 'data/official_space/train_rows.csv')))
    pockets, tasks, manifest = {}, [], []
    for pid, key in enumerate([str(x) for x in d['pocket_keys']]):
        idxs = np.flatnonzero(pids == pid)
        if not len(idxs):
            raise ValueError(key)
        row = int(np.asarray(d['target_row'])[idxs[0]])
        pdb_rel = rows[row]['pdb_path']
        pdb = root / 'data' / pdb_rel
        sdf = root / 'data' / pdb_rel.replace('_pocket10.pdb', '.sdf')
        if not pdb.is_file() or not sdf.is_file():
            raise FileNotFoundError(f'{key}: {pdb} / {sdf}')
        rec = out / 'receptors' / f'{pid:02d}.pdbqt'
        if not rec.exists():
            subprocess.run([args.obabel, str(pdb), '-O', str(rec), '-xr'], check=True,
                           capture_output=True)
        mol = Chem.MolFromMolFile(str(sdf), removeHs=False, sanitize=True)
        if mol is None:
            raise ValueError(f'cannot read {sdf}')
        c = mol.GetConformer().GetPositions()
        center = ((c.min(0) + c.max(0)) / 2).astype(float).tolist()
        size = np.maximum(c.max(0) - c.min(0) + 20.0, 20.0).astype(float).tolist()
        pockets[pid] = dict(key=key, row=row, receptor=f'receptors/{pid:02d}.pdbqt',
                            center=center, size=size, pdb=pdb_rel)
        ref = out / 'ligands' / f'ref_{pid:02d}.pdbqt'
        tasks.append((str(sdf), ref, True))
        manifest.append(dict(arm='ref', pocket=pid, key=key, row=row, attempt=-1,
                             smiles=rows[row]['smiles'], ligand=f'ligands/{ref.name}',
                             receptor=f'receptors/{pid:02d}.pdbqt', center=center,
                             size=size, exh=args.exh))

    for arm in args.arms.split(','):
        f = Path(args.results) / arm / 'molecules.csv'
        df = pd.read_csv(f, keep_default_na=False)
        df = df[(df['attempt'] < args.limit) & (df['valid'].astype(str).str.lower() == 'true')]
        for r in df.itertuples(index=False):
            pid = int(r.pocket_id)
            if pid not in pockets:
                continue
            smi = str(r.smiles)
            h = __import__('hashlib').md5(smi.encode()).hexdigest()[:12]
            dest = out / 'ligands' / f'{h}.pdbqt'
            tasks.append((smi, dest, False))
            manifest.append(dict(arm=arm, pocket=pid, key=pockets[pid]['key'], row=pockets[pid]['row'],
                                 attempt=int(r.attempt), smiles=smi, ligand=f'ligands/{h}.pdbqt',
                                 receptor=pockets[pid]['receptor'], center=pockets[pid]['center'],
                                 size=pockets[pid]['size'], exh=args.exh))

    def run(t):
        smi, dest, is_ref = t
        return ref_pdbqt(smi, dest) if is_ref else ligand_pdbqt(smi, dest)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        ok = list(ex.map(run, tasks))
    have = {t[1].name for t, good in zip(tasks, ok) if good}
    jobs = []
    for rec in manifest:
        if Path(rec['ligand']).name not in have:
            continue
        jobs.append(dict(rec, out=f'out/{rec["arm"]}_{len(jobs):06d}.pdbqt', tag=rec['arm']))
    with open(out / 'jobs.jsonl', 'w', encoding='utf-8') as fh:
        for j in jobs:
            fh.write(json.dumps(j) + '\n')
    meta = dict(n_jobs=len(jobs), limit=args.limit, arms=args.arms.split(','),
                exhaustiveness=args.exh, pockets={str(k): v for k, v in pockets.items()},
                protocol='AutoDock Vina 1.1.2 local box: reference range +10 A/side, min 20 A; '
                         'exhaustiveness 8, seed 0, cpu 1; reference re-docked with the same box')
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print('prepared', len(have), 'failed', len(tasks) - len(have), 'jobs', len(jobs), flush=True)


if __name__ == '__main__':
    main()

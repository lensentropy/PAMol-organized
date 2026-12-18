"""Residue-level interaction profiles from real CrossDocked complexes.

The profile is a deliberately coarse, reproducible structural summary, not a
claim of experimental binding modes:

  6 interaction channels: H-bond, hydrophobic, pi-pi, salt bridge, halogen,
                          total residue contacts
  5 residue-class channels: acidic, basic, polar, aromatic, other

Each channel counts *distinct residues* (capped at 3, then divided by 3).
Receptor-only evidence E contains residue composition, donor/acceptor atom
counts, charge counts, radius of gyration and box dimensions.  No ligand
information enters E.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

CHANNELS = ['hbond', 'hydrophobic', 'pipi', 'salt', 'halogen', 'contact',
            'acidic', 'basic', 'polar', 'aromatic', 'other']
AROMATIC_RES = {'PHE', 'TYR', 'TRP', 'HIS'}
ACIDIC_RES = {'ASP', 'GLU'}
BASIC_RES = {'LYS', 'ARG', 'HIS'}
POLAR_RES = {'SER', 'THR', 'ASN', 'GLN', 'CYS', 'TYR', 'HIS'}
HYDROPHOBIC_RES = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO', 'GLY'}


def parse_pdb(path):
    """Return (residues, atoms) from ATOM records; residues maps (chain,resSeq,resname) -> atom indices."""
    atoms, residues = [], defaultdict(list)
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line.startswith('ATOM'):
                continue
            name = line[12:16].strip()
            resname = line[17:20].strip()
            chain = line[21].strip()
            try:
                resseq = int(line[22:26])
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            element = (line[76:78].strip() or name[:1]).upper()
            if element == 'H':
                continue
            idx = len(atoms)
            atoms.append((element, x, y, z, name, resname, chain, resseq))
            residues[(chain, resseq, resname)].append(idx)
    return residues, atoms


def ligand_mol(path):
    from rdkit import Chem
    suppl = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)
    if len(suppl) == 0 or suppl[0] is None:
        raise ValueError(f'cannot parse ligand {path}')
    return suppl[0]


def _centroid(coords):
    return coords.mean(axis=0)


def profile(pdb_path, sdf_path):
    from rdkit import Chem
    residues, rec = parse_pdb(pdb_path)
    mol = ligand_mol(sdf_path)
    conf = mol.GetConformer()
    lig = np.asarray([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=np.float64)
    elems = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    if len(lig) == 0 or len(rec) == 0:
        raise ValueError('empty ligand or receptor')
    rec_xyz = np.asarray([[a[1], a[2], a[3]] for a in rec], dtype=np.float64)
    rec_el = [a[0] for a in rec]
    rec_res = [a[5] for a in rec]
    rec_key = [(a[6], a[7], a[5]) for a in rec]
    d = np.linalg.norm(lig[:, None, :] - rec_xyz[None, :, :], axis=-1)

    def residue_set(mask):
        out = set()
        for li, ri in zip(*np.nonzero(mask)):
            out.add(rec_key[ri])
        return out

    # H-bond: ligand N/O to receptor N/O <= 3.5 A
    lig_po = np.array([e in ('N', 'O') for e in elems])
    rec_po = np.array([e in ('N', 'O') for e in rec_el])
    hb = set()
    hb_mask = (d <= 3.5) & lig_po[:, None] & rec_po[None, :]
    for li, ri in zip(*np.nonzero(hb_mask)):
        hb.add(rec_key[ri])

    # Hydrophobic: ligand carbon not bonded to N/O to receptor carbon <= 4.0 A
    lig_c = np.array([e == 'C' for e in elems])
    rec_c = np.array([e == 'C' for e in rec_el])
    polar_neighbor = np.zeros(len(elems), bool)
    for atom in mol.GetAtoms():
        if atom.GetSymbol().upper() in ('N', 'O'):
            for nb in atom.GetNeighbors():
                if nb.GetSymbol().upper() == 'C':
                    polar_neighbor[nb.GetIdx()] = True
    hydro = residue_set((d <= 4.0) & lig_c[:, None] & ~polar_neighbor[:, None] & rec_c[None, :])

    # pi-pi: one centroid per aromatic receptor residue, ligand aromatic ring centroid <= 5.5 A
    lig_cent = []
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            lig_cent.append(_centroid(lig[list(ring)]))
    rec_cent = {}
    for key, idxs in residues.items():
        if key[2] in AROMATIC_RES:
            coords = rec_xyz[idxs]
            rec_cent[key] = _centroid(coords)
    pipi = set()
    for c in lig_cent:
        for key, rc in rec_cent.items():
            if np.linalg.norm(c - rc) <= 5.5:
                pipi.add(key)

    # Salt bridge: ligand charged atom to opposite-charge receptor residue <= 5.5 A
    lig_charge = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=int)
    salt = set()
    for li in np.flatnonzero(lig_charge):
        q = lig_charge[li]
        for key, idxs in residues.items():
            if (q > 0 and key[2] in ACIDIC_RES) or (q < 0 and key[2] in BASIC_RES):
                if d[li, idxs].min() <= 5.5:
                    salt.add(key)

    # Halogen bond: ligand Cl/Br/I to receptor N/O <= 3.5 A
    hal = np.array([e in ('CL', 'BR', 'I') for e in elems])
    halogen = set()
    if hal.any():
        for li in np.flatnonzero(hal):
            for rj in np.flatnonzero(rec_po):
                if d[li, rj] <= 3.5:
                    halogen.add(rec_key[rj])

    # Any heavy-atom contact <= 4.5 A, and residue classes
    contact = residue_set(d <= 4.5)
    classes = {'acidic': set(), 'basic': set(), 'polar': set(), 'aromatic': set(), 'other': set()}
    for key in contact:
        rn = key[2]
        if rn in ACIDIC_RES:
            classes['acidic'].add(key)
        elif rn in BASIC_RES:
            classes['basic'].add(key)
        elif rn in AROMATIC_RES:
            classes['aromatic'].add(key)
        elif rn in POLAR_RES:
            classes['polar'].add(key)
        else:
            classes['other'].add(key)
    counts = [len(hb), len(hydro), len(pipi), len(salt), len(halogen), len(contact),
              len(classes['acidic']), len(classes['basic']), len(classes['polar']),
              len(classes['aromatic']), len(classes['other'])]
    prof = np.minimum(np.asarray(counts, dtype=np.float32), 3.0) / 3.0

    # Receptor-only evidence
    n_res = len(residues)
    comp = {k: sum(1 for key in residues if key[2] in v) for k, v in
            (('acidic', ACIDIC_RES), ('basic', BASIC_RES), ('polar', POLAR_RES),
             ('aromatic', AROMATIC_RES), ('hydrophobic', HYDROPHOBIC_RES))}
    n_don = sum(1 for e, n in zip(rec_el, [a[4] for a in rec]) if e == 'N' and n.startswith('N'))
    n_acc = sum(1 for e in rec_el if e == 'O')
    n_chg = sum(1 for key in residues if key[2] in ACIDIC_RES | BASIC_RES)
    center = rec_xyz.mean(0)
    rg = float(np.sqrt(((rec_xyz - center) ** 2).sum(1).mean()))
    box = rec_xyz.max(0) - rec_xyz.min(0)
    vol = float(np.prod(np.maximum(box, 1.0)))
    evidence = np.asarray([n_res, comp['acidic'], comp['basic'], comp['polar'], comp['aromatic'],
                           comp['hydrophobic'], n_don, n_acc, n_chg, rg, *box, n_res / vol],
                          dtype=np.float32)
    return prof, evidence


def _worker(args):
    key, pdb, sdf, row = args
    try:
        p, e = profile(pdb, sdf)
        return key, p, e, row, None
    except Exception as exc:  # noqa: BLE001
        return key, None, None, row, f'{type(exc).__name__}: {exc}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default='/root/autodl-tmp/BWM_PAMol/data')
    ap.add_argument('--out', default='/root/autodl-tmp/BWM_PAMol/data/phase2')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--per-pocket', type=int, default=2)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, seen = [], defaultdict(int)
    for split in ('train', 'test'):
        rows = list(csv.DictReader(open(data / 'official_space' / f'{split}_rows.csv')))
        for row in rows:
            p = row['pdb_path']
            key = p.split('/')[0]
            if seen[key] >= args.per_pocket:
                continue
            seen[key] += 1
            pdb = data / p
            sdf = data / p.replace('_pocket10.pdb', '.sdf')
            if pdb.is_file() and sdf.is_file():
                tasks.append((key, str(pdb), str(sdf), row['row']))
    print(f'{len(tasks)} complexes from {len(seen)} pockets', flush=True)
    from concurrent.futures import ProcessPoolExecutor
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (key, prof, ev, row, err) in enumerate(ex.map(_worker, tasks)):
            if prof is not None:
                results.append((key, prof, ev, row))
            if (k + 1) % 200 == 0:
                print(f'{k+1}/{len(tasks)} done, ok={len(results)}', flush=True)
    keys = np.array([r[0] for r in results])
    np.savez(out / 'profiles.npz', keys=keys,
             profile=np.stack([r[1] for r in results]),
             evidence=np.stack([r[2] for r in results]),
             row=np.asarray([int(r[3]) for r in results], dtype=np.int64))
    errors = len(tasks) - len(results)
    (out / 'manifest.json').write_text(json.dumps(dict(n=len(results), errors=errors,
                                                       channels=CHANNELS), indent=1))
    print(f'wrote {out}/profiles.npz; ok={len(results)} errors={errors}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Prepare one receptor and one reference input for each official PAMol test row."""

import argparse
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def docking_center(path):
    remarks, atoms = {}, []
    for line in path.read_text().splitlines():
        if line.startswith('REMARK'):
            for axis in 'XYZ':
                if f'CENTER_{axis}' in line:
                    remarks[axis] = float(line.split()[-1])
        elif line.startswith('ATOM'):
            atoms.append(tuple(float(line[s:s + 8]) for s in (30, 38, 46)))
    if not atoms:
        raise ValueError(f'No receptor ATOM records in {path}')
    center = [remarks.get(axis) for axis in 'XYZ']
    if not all(center):
        center = [mean(char) for char in zip(*atoms)]
    return [float(f'{value:.4f}') for value in center], len(atoms)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--test-csv', type=Path, required=True)
    cli.add_argument('--dataset', type=Path, required=True)
    cli.add_argument('--adt', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    with args.test_csv.open(newline='', encoding='utf-8-sig') as file:
        test = list(csv.DictReader(file))
    paths = [Path(row['pdb_path']) for row in test]
    if len(paths) != 47 or len(set(paths)) != 47 or len({p.parts[0] for p in paths}) != 46:
        raise ValueError('Expected 47 unique official receptor paths across 46 pocket groups')
    dataset = args.dataset.resolve(strict=True)
    sources = []
    for path in paths:
        source = (dataset / path).resolve(strict=True)
        if source.suffix != '.pdb' or not source.is_relative_to(dataset):
            raise ValueError(f'Invalid receptor path {path}')
        sources.append(source)

    out = args.out.absolute()
    out.mkdir(parents=True, exist_ok=False)
    receptors = out / 'receptors'
    receptors.mkdir()
    pythonsh = args.adt / 'bin/pythonsh'
    script = args.adt / 'MGLToolsPckgs/AutoDockTools/Utilities24/prepare_receptor4.py'

    def prepare(pair):
        row, source = pair
        receptor = receptors / f'{row:02d}_{paths[row].parts[0]}.pdbqt'
        with (receptors / f'{row:02d}.log').open('w') as log:
            subprocess.run([str(pythonsh), str(script), '-r', str(source), '-o', str(receptor)],
                           cwd=receptors, stdout=log, stderr=subprocess.STDOUT, check=True)
        center, count = docking_center(receptor)
        return {'row': row, 'pdb_path': paths[row].as_posix(), 'source_sha256': sha256(source),
                'pdbqt': receptor.relative_to(out).as_posix(), 'pdbqt_sha256': sha256(receptor),
                'key': paths[row].parts[0], 'reference_smiles': test[row]['smiles'],
                'center': center, 'atom_count': count}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(prepare, enumerate(sources)))
    if rows[24]['pdbqt_sha256'] == rows[25]['pdbqt_sha256']:
        raise ValueError('The two official NOS1 rows must preserve their distinct receptors')
    manifest = {'test_csv_sha256': sha256(args.test_csv), 'n_test': len(rows),
                'prepare_receptor_sha256': sha256(script), 'rows': rows}
    (out / 'receptor_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Prepared and hashed {len(rows)} row-specific receptors')


if __name__ == '__main__':
    main()

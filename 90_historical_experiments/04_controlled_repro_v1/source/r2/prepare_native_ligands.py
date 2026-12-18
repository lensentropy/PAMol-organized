#!/usr/bin/env python3
"""Prepare documented native-reference SDF inputs for the unified QVina run."""

import argparse
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--panel', type=Path, required=True)
    cli.add_argument('--dataset', type=Path, required=True)
    cli.add_argument('--obabel', type=Path, required=True)
    args = cli.parse_args()
    panel = args.panel.resolve(strict=True)
    source = args.dataset.resolve(strict=True)
    receptors = json.loads((panel / 'receptor_manifest.json').read_text())['rows']
    out = panel / 'native_ligands'
    out.mkdir(exist_ok=True)

    def prepare(record):
        row = int(record['row'])
        ligand = (source / record['pdb_path'].removesuffix('_pocket10.pdb')).with_suffix('.sdf').resolve(strict=True)
        if not ligand.is_relative_to(source):
            raise ValueError(f'Native ligand outside source at row {row}')
        dest = out / f'{row:02d}.pdbqt'
        log = out / f'{row:02d}.log'
        with log.open('w') as stream:
            subprocess.run([str(args.obabel), str(ligand), '-O', str(dest), '-p', '7.4'],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        if not dest.is_file() or not any(line.startswith(('ATOM', 'HETATM')) for line in dest.read_text().splitlines()):
            raise ValueError(f'Missing OpenBabel ligand coordinates at row {row}')
        return {'row': row, 'key': record['key'], 'ligand': dest.name, 'ligand_sha256': sha256(dest),
                'sdf_path': ligand.relative_to(source).as_posix(), 'sdf_sha256': sha256(ligand)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        result = list(pool.map(prepare, receptors))
    with (panel / 'native_ligands.csv').open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f'Prepared {len(result)} separate native ligands. Reference scores will be reconstructed.')


if __name__ == '__main__':
    main()

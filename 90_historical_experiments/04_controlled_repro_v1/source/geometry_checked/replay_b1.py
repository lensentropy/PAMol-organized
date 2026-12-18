#!/usr/bin/env python3
"""Extend the frozen historical B1 retrieval sample with a fixed generation budget."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from pmlab.models import OriginalGenerator


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'checkpoint', 'test-csv', 'test-rows', 'out'):
        cli.add_argument('--' + arg, type=Path, required=True)
    args = cli.parse_args()
    latents = args.source / 'latents.npy'
    conditions = args.source / 'conditions.npy'
    candidate_hashes = {conditions: '3da933e2b022bc2477c48069fe71d792b6235fb11cbe8c3990d0488265ad324c',
                        latents: '051aa4b396b940b1c8142df0945e93cf33d1b1507946ff5435ebfceda57c08d2',
                        args.checkpoint: '7a4b0ebb2b46e81f0d71144691235bc7fc987aff9ce64afd8f8c0ad42d65f766'}
    if any(sha256(path) != digest for path, digest in candidate_hashes.items()):
        raise ValueError('Historical B1 frozen assets do not match the audited hashes')
    original = np.load(latents).reshape(47, 256, 512)
    selected = np.load(conditions)
    if selected.shape != (47, 16, 512):
        raise ValueError('The historical condition matrix must contain sixteen fixed donors per row')
    indices = np.load(args.source / 'pocket_index.npy')
    if not np.array_equal(indices, np.repeat(np.arange(47), 256)):
        raise ValueError('Archived B1 attempts do not follow the original test-row order')
    with args.test_csv.open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    with np.load(args.test_rows, allow_pickle=True) as test:
        if [r['pdb_path'] for r in rows] != list(test['pdb_path']):
            raise ValueError('Test manifest differs from preprocessed official row order')
        groups = list(test['group'])

    layer = OriginalGenerator().net.eval()
    layer.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=False)['model'])
    replay_seed = 20261212
    generator = torch.Generator(device='cpu').manual_seed(replay_seed)
    extended = np.empty((47, 1000, 512), dtype=np.float32)
    extended[:, :256] = original
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(47):
            donors = torch.from_numpy(selected[i]).repeat(47, 1)[:744]
            noise = torch.randn((744, 512), generator=generator) * .6
            extended[i, 256:] = layer(torch.cat((noise, donors), dim=1)).numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / 'latents.npy', extended.reshape(-1, 512))
    np.save(args.out / 'conditions.npy', selected)
    with (args.out / 'attempts.csv').open('w', newline='', encoding='utf-8') as file:
        fields = ['row_index', 'attempt', 'key', 'group', 'pdb_path', 'ref_smiles', 'source']
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerows(dict(row_index=i, attempt=j, key=row['pdb_path'].split('/')[0],
                                  group=groups[i], pdb_path=row['pdb_path'], ref_smiles=row['smiles'],
                                  source='archived_prefix' if j < 256 else 'fixed_extension') for j in range(1000))
    meta = dict(name='b1_replay', split='test', n_rows=47, attempts_per_row=1000, checkpoint=str(args.checkpoint),
                historical_prefix_per_row=256, extra_per_row=744, train_donors_per_row=16, z_sigma=.6,
                historical_seed=0, seed=replay_seed, seconds=None, appended_generation_seconds=time.monotonic()-start,
                source_sha256={path.name: digest for path, digest in candidate_hashes.items()},
                selection_history='Previously used the official test rows for historical model selection. Exploratory reference.')
    (args.out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('B1 archived prefix and fixed extension saved for all 47 rows')


if __name__ == '__main__':
    main()

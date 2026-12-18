#!/usr/bin/env python3
"""Export selected B0 or D4 conditions as new ModuleLab RowData files."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from fit_conditioner import Conditioner, Rows


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def features(model, rows, split, source, batch_size, device):
    count = len(source['graph_index'])
    result = np.empty((2, count, 768), dtype=np.float32)
    seq, graph_ids, lengths = source['ps'], source['graph_index'], source['lens']
    for start in range(0, count, batch_size):
        ids = np.arange(start, min(start + batch_size, count))
        graphs, sequence = rows.batch(split, ids, device, seq, graph_ids, lengths)
        ph, fp, _ = model(graphs, sequence)
        result[0, ids] = ph.cpu().numpy()
        result[1, ids] = fp.cpu().numpy()
        if start % (256 * batch_size) == 0:
            print(json.dumps({'export_split': split, 'rows': ids[-1].item() + 1,
                              'total_rows': count}), flush=True)
    if not np.isfinite(result).all() or np.any(np.linalg.norm(result[1], axis=1) < 1e-8):
        raise ValueError(f'Found nonfinite or zero {split} fusion feature')
    return result


def save_npz(dest, source):
    temp = dest.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.savez(stream, **source)
    os.replace(temp, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Exporter requires an empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if 'dev_loss' not in ckpt:
        raise ValueError('Export requires best.pt selected by dev, not latest.pt')
    cfg = ckpt['config']
    cp_meta = {'mode': cfg['mode'], 'best_epoch': ckpt['epoch'], 'dev_loss': ckpt['dev_loss']}
    rows = Rows(Path(cfg['source']), Path(cfg['graphs']))
    if cfg.get('split_sha256', rows.split_sha256) != rows.split_sha256:
        raise ValueError('Export data split differs from the selected checkpoint')
    model = Conditioner(cfg['mode'])
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(args.device).eval()
    del ckpt
    torch.set_float32_matmul_precision('high')

    with np.load(rows.source / 'rows_v2.npz', allow_pickle=True) as train_npz:
        train = {k: train_npz[k] for k in train_npz.files if k not in ('ph', 'fp')}
    with np.load(rows.source / 'test_rows_v2.npz', allow_pickle=True) as test_npz:
        test = {k: test_npz[k] for k in test_npz.files if k not in ('ph', 'fp')}
    if len(test['graph_index']) != 47 or len(set(test['group'])) != 46:
        raise ValueError('Expected official test partition of 47 rows, 46 pocket groups')
    if set(train['key']) & set(test['key']):
        raise ValueError('Official train and test pocket keys overlap')

    train['ph'], train['fp'] = features(model, rows, 'train', train, args.batch_size, args.device)
    train_only_fp = train['fp'][rows.train]
    fp_mean = train_only_fp.mean(0).astype(np.float32)
    fp_std = np.maximum(train_only_fp.std(0), 1e-3).astype(np.float32)
    train.update(fp_mean=fp_mean, fp_std=fp_std)
    test['ph'], test['fp'] = features(model, rows, 'test', test, args.batch_size, args.device)
    test.update(fp_mean=fp_mean, fp_std=fp_std)
    train_file = args.output / 'rows_v2.npz'
    test_file = args.output / 'test_rows_v2.npz'
    save_npz(train_file, train)
    save_npz(test_file, test)
    for name in ('esm2_640', 'prott5_1024'):
        for split in ('train', 'test'):
            filename = f'{name}_{split}.npy'
            source = (rows.source / filename).resolve()
            if source.is_file():
                (args.output / filename).symlink_to(source)
    meta = {**cp_meta, 'config': cfg, 'checkpoint': str(args.checkpoint.resolve()),
            'checkpoint_sha256': sha256(args.checkpoint),
            'rows_v2_sha256': sha256(train_file), 'test_rows_v2_sha256': sha256(test_file),
            'n_train_rows': len(rows.train), 'n_dev_rows': len(rows.dev),
            'n_test_rows': len(test['group']), 'n_test_groups': len(set(test['group']))}
    (args.output / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()

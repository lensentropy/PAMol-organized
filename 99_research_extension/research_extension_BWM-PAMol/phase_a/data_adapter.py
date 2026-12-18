"""官方行序严格对齐；不裁切、不用 c*，按 v1 口袋留出开发集。"""
import argparse
import csv
import json
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from torch.utils.data import Dataset


COUNTS = {'train': (53268, 99981), 'test': (47, 100)}


def require(ok, text):
    if not ok:
        raise ValueError(f'BLOCKED: {text}')


def matrix(path, n, width, squeeze=False):
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if squeeze and a.shape == (n, 1, width):
        a = a[:, 0, :]
    require(a.shape == (n, width) and a.dtype.kind == 'f',
            f'{path}: 需要浮点 {(n, width)}，实际 {a.shape} / {a.dtype}')
    return a


def add_data_args(p):
    p.add_argument('--work', type=Path, required=True, help='含 adapter_data/official_space/dev_split')
    p.add_argument('--features', type=Path, required=True, help='含 protein_hgnn_mcf_* 的目录')


class Pairs(Dataset):
    def __init__(self, work, features, lane='train', *, real=False):
        n, nf = COUNTS[lane]
        work, features = Path(work), Path(features)
        space = work / 'official_space'
        with (space / f'{lane}_rows.csv').open(newline='', encoding='utf-8-sig') as f:
            self.rows = list(csv.DictReader(f))
        require(len(self.rows) == n and all(int(r['row']) == i for i, r in enumerate(self.rows)),
                f'{lane}_rows.csv 必须是 {n} 行且按官方 0-based 索引顺序')
        self.keys = []
        for r in self.rows:
            path = PurePosixPath(r['pdb_path'].strip().replace('\\', '/'))
            require(not path.is_absolute() and '..' not in path.parts and len(path.parts) >= 2,
                    f'无效相对口袋路径: {path}')
            self.keys.append(path.parts[0])
        fp = matrix(features / f'protein_hgnn_mcf_{lane}.npy', nf, 768)
        self.real = matrix(space / f'{lane}_latents.npy', n, 512, squeeze=True) if real else None
        with np.load(work / 'adapter_data' / f'{lane}.npz', allow_pickle=False) as ad:
            fi = ad['feat_row']
            require(fi.shape == (n,) and fi.dtype.kind in 'iu' and np.all((fi >= 0) & (fi < nf)),
                    f'{lane} feat_row 数量、类型或索引范围不匹配')
            matched = ad['matched']
            require(matched.shape == (n,) and matched.dtype == np.bool_ and matched.all(),
                    f'{lane} 存在未匹配配对；不静默丢行')
            self.feat_row = fi.astype(np.int64)
            self.fp = np.asarray(fp[fi], dtype=np.float32)
            require(np.isfinite(self.fp).all() and np.array_equal(self.fp, ad['pocket']),
                    f'{lane} Fp 与 adapter 的副本不一致：核对同一缓存版本与行序')
            if real:
                valid = ad['valid']
                require(valid.shape == (n,) and valid.dtype == np.bool_ and valid.all(),
                        f'{lane} 包含未成功编码的官方 latent')
                require(np.isfinite(self.real).all() and np.array_equal(self.real.astype(np.float32), ad['ligand']),
                        f'{lane} 官方 latent 与 adapter 副本不一致：核对配对顺序')
        self.keys = np.asarray(self.keys)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, row):
        item = {'row': int(row), 'feat_row': int(self.feat_row[row]), 'fp': self.fp[row]}
        if self.real is not None:
            item['real'] = np.array(self.real[row], dtype=np.float32)
        return item

    def groups(self, ids):
        result = {}
        for i in ids:
            result.setdefault(str(self.keys[i]), []).append(int(i))
        return result


def dev_split(work, pairs):
    root = Path(work) / 'dev_split'
    manifest = json.loads((root / 'dev_split.json').read_text(encoding='utf-8'))
    keys = manifest['dev_pockets']
    require(len(keys) == len(set(keys)) == 100 and set(keys) <= set(pairs.keys), '必须使用 v1 dev100')
    test_keys = set(manifest['official_test_pockets'])
    require(len(test_keys) == 46 and not (set(pairs.keys) & test_keys), '官方 test 口袋标识异常或泄漏')
    mask = np.isin(pairs.keys, keys)
    train, dev = np.flatnonzero(~mask), np.flatnonzero(mask)
    for name, ids in [('train_pairs', train), ('dev_pairs', dev)]:
        require(len(ids) == manifest['n_' + name], f'{name} 与 v1 清单计数不符')
        saved = np.load(root / f'{name}.npy', allow_pickle=False)
        require(saved.shape == ids.shape and saved.dtype.kind in 'iu' and np.array_equal(np.sort(saved), ids),
                f'{name} 与口袋分组及官方行序不符')
    reps = np.asarray(manifest['dev_rows'])
    groups = pairs.groups(dev)
    require(np.array_equal(reps, [groups[key][0] for key in keys]), 'dev_rows 与 v1 代表行不符')
    # Fp is a pocket-level feature (no ligand); the same protein structure can back
    # two different pocket keys on opposite sides of the pocket-key split.  That is
    # not ligand leakage, so only the pocket-key disjointness is enforced here.
    return train, dev, reps, test_keys


def cached_stats(pairs, train):
    a = pairs.fp[train]
    mean, std = a.mean(0, dtype=np.float64), a.std(0, dtype=np.float64)
    return torch.from_numpy(mean.astype('float32')), torch.from_numpy(np.where(std < 1e-6, 1, std).astype('float32'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_data_args(p)
    args = p.parse_args()
    pairs = Pairs(args.work, args.features, real=True)
    train, dev, reps, _ = dev_split(args.work, pairs)
    print(json.dumps({'official_pairs': len(pairs), 'train': len(train), 'dev': len(dev), 'dev_pockets': len(reps)}))


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError) as exc:
        raise SystemExit(f'BLOCKED: {exc}') from exc

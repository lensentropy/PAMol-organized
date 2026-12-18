"""本机小样本联调：临时随机 checkpoint/数组；不依赖真实数据、GPU 或 DDC。"""
import csv
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

import data_adapter as da
import sample_eval
import train_condition as tc
from model_official import NAMES, load_official


def fixture(root, repo):
    weights, work, feat = (root / p for p in ('weights', 'work', 'features'))
    for d in (weights, work / 'official_space', work / 'adapter_data', work / 'dev_split', feat):
        d.mkdir(parents=True, exist_ok=True)
    for file, cls, filename in NAMES.values():
        path = repo / 'models' / f'{file}.py'
        ns = {}
        exec(compile(path.read_bytes(), str(path), 'exec'), ns)
        with torch.device('meta'):
            body = ns[cls]((1, 512)).model
        body.to_empty(device='cpu')
        for layer in body.modules():
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
        torch.save({'data_shape': (1, 512), 'model': body.state_dict()}, weights / filename)
    rng = np.random.default_rng(42)
    dev = [f'dev{i:03}' for i in range(100)]
    test = [f'test{i:03}' for i in range(46)]
    train = dev + ['train0']*4 + ['train1']*4
    for lane, keys in [('train', train), ('test', test + test[-1:])]:
        n, nf = da.COUNTS[lane]
        with (work / 'official_space' / f'{lane}_rows.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(('row', 'pdb_path'))
            w.writerows((i, f'{key}/b.pdb') for i, key in enumerate(keys))
        fp = rng.normal(size=(nf, 768)).astype('float32')
        fi = rng.permutation(nf)[:n]
        real = rng.normal(size=(n, 512)).astype('float32')
        np.save(feat / f'protein_hgnn_mcf_{lane}.npy', fp)
        np.save(work / 'official_space' / f'{lane}_latents.npy', real[:, None])
        np.savez(work / 'adapter_data' / f'{lane}.npz', feat_row=fi, ligand=real,
                 pocket=fp[fi], valid=np.ones(n, bool), matched=np.ones(n, bool))
    split = work / 'dev_split'
    (split / 'dev_split.json').write_text(json.dumps(dict(dev_pockets=dev, official_test_pockets=test,
        dev_rows=list(range(100)), n_train_pairs=8, n_dev_pairs=100)), encoding='utf-8')
    np.save(split / 'train_pairs.npy', np.arange(100, 108))
    np.save(split / 'dev_pairs.npy', np.arange(100))
    return ['--repo', str(repo), '--work', str(work), '--features', str(feat),
            '--weights', str(weights), '--device', 'cpu'], weights


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    repo = Path(__file__).resolve().parents[2] / 'upstream' / 'pamol_official'
    with tempfile.TemporaryDirectory() as tmp, patch.dict(da.COUNTS, train=(108, 120)):
        root = Path(tmp)
        common, weights = fixture(root, repo)
        out = root / 'train'
        with patch.object(sys, 'argv', ['train'] + common +
                          ['--out', str(out), '--epochs', '2', '--batch', '4', '--n-critic', '2',
                           '--early-stop-patience', '1']):
            tc.main()
        ck = out / 'latest.pt'
        saved = tc.load_trusted(ck)
        assert saved['epoch'] == 2 and (out / 'best.pt').is_file()
        assert saved['bodies'] == {}
        torch.manual_seed(0)
        official = load_official(repo, weights)
        assert not torch.equal(saved['g_projection']['0.weight'], official['g'].condition_MLE[0].weight)
        assert not torch.equal(saved['cd_projection']['weight'], official['cd'].condition_MLE.weight)
        for split, budget, count in [('dev', ['--rows', '5', '--attempts', '10', '--probe', 'scale'], 200),
                                      ('test', [], 4700)]:
            out2 = root / split
            with patch.object(sys, 'argv', ['sample'] + common + budget + ['--stage', 'generate', '--split', split,
                              '--out', str(out2), '--checkpoint', str(ck)]):
                sample_eval.main()
            assert np.load(out2 / 'latents.npy').shape == (count, 512)
        fp = root / 'features' / 'protein_hgnn_mcf_train.npy'
        np.save(fp, np.zeros((119, 768), dtype=np.float32))
        try:
            da.Pairs(root / 'work', root / 'features', real=True)
        except ValueError as exc:
            assert 'BLOCKED:' in str(exc)
        else:
            raise AssertionError('错误 Fp 行数未拦截')
    print('PASS: 冻结主体、G/C_D 投影更新、probe/47×100 latent 采样与错行拦截')


if __name__ == '__main__':
    main()

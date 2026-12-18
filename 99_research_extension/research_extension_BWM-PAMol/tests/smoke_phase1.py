"""Synthetic CPU integration test; no official data, decoder, or TensorFlow required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from bwm.metrics import molecule_table, molecular_summary
from bwm.model import HOLD, Refiner, build_models, generator_body, load_generator
from bwm.train_generator import make_rng


def synthesize(root):
    rng = np.random.default_rng(42)
    smiles = ['CCOc1ccc(C(=O)NCC)cc1', 'CC(=O)Nc1ccc(O)cc1', 'CCN(CC)C(=O)c1ccccc1',
              'CC(C)Cc1ccc(C(C)C(=O)O)cc1', 'COc1ccc(CCN(C)C)cc1', 'CC(C)O',
              'CC(C)c1ccc(O)cc1', 'Cc1ccccc1C(=O)O', 'c1ccc2[nH]ccc2c1', 'CC(C)c1nccs1']
    for sub in ('official_space', 'adapter_data', 'features', 'inversion', 'dev_split'):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for split, labels, size in [('train', list('abcd'), 200), ('test', list('xy'), 20)]:
        ids = np.arange(size)
        n_stage = size + 8
        feat_row = rng.permutation(n_stage)[:size]
        key = np.array(labels)[ids % len(labels)]
        centers = rng.normal(size=(len(labels), 768)).astype(np.float32)
        pocket = centers[ids % len(labels)] * np.float32(15) + np.float32(42)
        stage_pocket = np.zeros((n_stage, 768), dtype=np.float32)
        stage_pocket[feat_row] = pocket
        h = rng.normal(size=(size, 512)).astype(np.float32)
        pd.DataFrame({'row': ids, 'smiles': [smiles[i] for i in rng.integers(len(smiles), size=size)],
                      'pdb_path': [f'{k}/rec{i}_pocket10.pdb' for k, i in zip(key, ids)],
                      'pdb_sequence': 'AA'}).to_csv(root / 'official_space' / f'{split}_rows.csv', index=False)
        np.save(root / 'official_space' / f'{split}_latents.npy', h[:, None])
        np.save(root / 'features' / f'protein_hgnn_mcf_{split}.npy', stage_pocket)
        np.savez(root / 'adapter_data' / f'{split}.npz', pocket=pocket, ligand=h,
                 valid=np.ones(size, bool), matched=np.ones(size, bool), feat_row=feat_row)
        if split == 'train':
            c = rng.normal(size=(size, 512)).astype(np.float32)
            np.save(root / 'inversion' / 'c_star_train.npy', c)
            np.save(root / 'inversion' / 'c_star_train_err.npy', np.zeros(size, np.float32))
            reenc = rng.normal(size=(n_stage, 512)).astype(np.float32)
            mask = rng.random(n_stage) >= .12
            np.save(root / 'features' / 'reenc_train_512.npy', reenc)
            np.save(root / 'features' / 'reenc_train_mask.npy', mask)
            np.save(root / 'features' / 'ha_train.npy', np.full(n_stage, 16, np.int32))
            tr, va = ids[key != 'd'], ids[key == 'd']
            for name, a in [('train_pairs', tr), ('dev_pairs', va)]:
                np.save(root / 'dev_split' / f'{name}.npy', a)
            (root / 'dev_split' / 'dev_split.json').write_text(json.dumps({
                'train_pairs': tr.tolist(), 'dev_pairs': va.tolist(), 'dev_rows': [int(va[0])],
                'dev_pockets': ['d'], 'official_test_pockets': ['x', 'y']}), encoding='utf-8')
            np.save(root / 'dev_split' / 'dev_real_latents.npy', h[va])
    torch.manual_seed(3)
    torch.save({'data_shape': (1, 512), 'latent_dim': 512, 'model': generator_body().state_dict()},
               root / 'generator.pth')


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='bwm-phase1-') as name:
        base = Path(name)
        synthesize(base / 'data')
        cfg = yaml.safe_load((CODE / 'configs' / 'phase1.yaml').read_text(encoding='utf-8'))
        cfg.update(device='cpu', cpu_threads=1)
        cfg['paths'].update(data_root='data', generator='generator.pth', checkpoints='checkpoints',
                            results='results', logs='logs', ddc_python='nonexistent-ddc-python')
        cfg['retrieval'].update(k=2, min_qed=.0)
        cfg['pairs'].update(max_distance=20., second_donor=True)
        cfg['options'].update(k=2, min_count=1)
        cfg['pca']['k'] = 8
        cfg['model'].update(width=32, policy_width=24)
        cfg['train'].update(steps=20, batch_size=16, warmup_steps=3, validate_every=10, log_every=10,
                            ema_decay=.99, mmd_weight=.05, mmd_min_batch=8)
        cfg['eval']['batch_size'] = 7
        config_file = base / 'config.yaml'
        config_file.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        def run(module, *cli):
            subprocess.run([sys.executable, '-m', 'bwm.' + module, '--config', str(config_file), *cli],
                           cwd=CODE, check=True, env=env)
        run('prepare_phase1')
        ckpt = base / 'checkpoints' / 'refiner_s0.pt'
        run('train_generator', '--seed', '0')
        last_path = base / 'checkpoints' / 'refiner_s0_last.pt'
        last = torch.load(last_path, map_location='cpu')
        assert last['step'] == 20
        run('train_generator', '--seed', '0', '--stop-after', '13')
        assert torch.load(last_path, map_location='cpu')['step'] == 13
        run('train_generator', '--seed', '0', '--resume', str(last_path))
        resumed = torch.load(last_path, map_location='cpu')
        for field in ('model', 'ema'):
            assert all(torch.equal(value, resumed[field][key]) for key, value in last[field].items())
        assert last['best_val_cfm'] == resumed['best_val_cfm']
        print('Deterministic resume: exact match from step 13 to 20', flush=True)
        prep = base / 'data' / 'phase1'
        for split in ('train', 'dev'):
            with np.load(prep / f'pairs_{split}.npz') as pairs:
                rows, donors = pairs['target_row'], pairs['donor_row']
                assert np.all(donors % 4 != 3) and np.all(rows % 4 != donors % 4)
                assert np.all((rows % 4 == 3) == (split == 'dev'))
                with np.load(base / 'data' / 'adapter_data' / 'train.npz') as adapter:
                    assert np.load(base / 'data' / 'features' / 'reenc_train_mask.npy')[adapter['feat_row'][rows]].all()
        for split, pockets in [('dev', 1), ('test', 2)]:
            target = base / split
            run('eval_generation', '--ckpt', str(ckpt), '--split', split, '--steps', '0,1,4,6,8',
                '--attempts', '16', '--decode', '--decode-limit', '0', '--seed', '4', '--out', str(target))
            summary = json.loads((target / 'results.json').read_text(encoding='utf-8'))
            assert summary['meta']['n_decoded'] == 0
            assert summary['meta']['total_attempts'] == pockets * 16
            h0 = np.load(target / 'steps_0' / 'latents.npy')
            generator = load_generator(base / 'data' / 'generator.pth', 'cpu')
            donors = np.load(target / 'steps_0' / 'donor_rows.npy')[:7]
            c = torch.from_numpy(np.load(base / 'data' / 'inversion' / 'c_star_train.npy')[donors])
            z = torch.randn((16, 512), generator=make_rng('cpu', 4, 20, 0))
            official = generator(torch.cat((z[:7], c), dim=1)).numpy()
            np.testing.assert_array_equal(h0[:7], official)
            pca = last['pca']['components'].numpy()
            for s in (1, 4, 6, 8):
                arm = target / f'steps_{s}'
                h = np.load(arm / 'latents.npy')
                diff = h - h0
                assert np.max(np.abs(diff)) > 1e-6
                np.testing.assert_allclose(diff, (diff @ pca.T) @ pca, atol=1e-6)
                for field in ('pocket_index', 'attempt_index', 'options', 'donor_rows'):
                    np.testing.assert_array_equal(np.load(arm / f'{field}.npy'), np.load(target / 'steps_0' / f'{field}.npy'))
                assert (arm / 'molecules.csv').is_file()
        field = Refiner(8, width=32)
        hold = field(torch.randn(3, 8), torch.randn(3, 8), torch.randn(3, 768),
                     torch.full((3,), HOLD), torch.rand(3))
        assert torch.equal(hold, torch.zeros_like(hold))
        molecules, fps = molecule_table(pd.DataFrame({'idx': [0, 1, 2, 3],
            'smiles': ['CCO', 'OCC', 'c1ccccc1', 'not-smiles']}), {'CCO'})
        metrics = molecular_summary(molecules, fps)
        assert metrics['validity'] == .75 and metrics['uniqueness'] == 2 / 3
        assert metrics['novelty'] == .5 and metrics['diversity'] > 0
        default_cfg = yaml.safe_load((CODE / 'configs' / 'phase1.yaml').read_text(encoding='utf-8'))
        full = build_models(default_cfg['pca']['k'], default_cfg['model'])
        counts = {name: sum(p.numel() for p in module.parameters()) for name, module in full.items()}
        print(f"Smoke trainable parameters: {last['parameter_counts']}; default: {counts}; "
              f"default total: {sum(counts.values()):,}", flush=True)
        print('PASS', flush=True)


if __name__ == '__main__':
    main()

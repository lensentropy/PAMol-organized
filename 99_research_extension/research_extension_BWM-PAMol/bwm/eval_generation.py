"""Compare fixed-budget Euler refinements of the same official G samples."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from .config import choose_device, load_config, seed_all, write_json
from .data import DonorBank, OfficialData, matrix, property_table
from .metrics import MMDReference, latent_summary, molecular_summary, molecule_table
from .model import EMA, HOLD, PCAState, build_models, load_generator, refine
from .train_generator import fingerprint, make_rng


def eval_pockets(data, split, limit, seed):
    row_split = 'test' if split == 'test' else 'train'
    groups = {'dev': data.dev_groups, 'train_subset': data.train_groups,
              'test': getattr(data, 'test_groups', None)}[split]
    keys = sorted(groups)
    if split == 'train_subset' and len(keys) > limit:
        rng = np.random.default_rng(seed)
        keys = sorted(rng.choice(keys, size=limit, replace=False).tolist())
    reps = data.representatives(row_split, groups)
    return row_split, keys, groups, reps


def choose_options(model, x0, fp, cfg, active, rng):
    ids = torch.as_tensor(active, device=x0.device)
    if cfg['sampling'] == 'uniform':
        option = ids[torch.randint(len(ids), (len(x0),), generator=rng, device=x0.device)]
    elif cfg['sampling'] == 'learned':
        probs = model(x0, fp)[:, ids].softmax(dim=-1)
        option = ids[torch.multinomial(probs, 1, generator=rng).squeeze(1)]
    else:
        raise ValueError(f'Unsupported option sampling: {cfg["sampling"]}')
    if cfg['allow_hold']:
        p = cfg['hold_probability']
        if not 0 <= p <= 1:
            raise ValueError('hold_probability must be within [0,1]')
        option = option.masked_fill(torch.rand(len(x0), device=x0.device, generator=rng) < p, HOLD)
    return option


def decode_arm(path, cfg, enabled, ids, seed):
    smiles_file = path / 'smiles.csv'
    if not enabled or not len(ids):
        return pd.DataFrame(columns=['idx', 'smiles', 'valid'])
    paths = cfg['paths']
    python = paths.get('ddc_python')
    if not python or shutil.which(python) is None:
        raise FileNotFoundError(f'DDC python missing: {python}. Set paths.ddc_python or omit --decode.')
    if not Path(paths['ddc_model']).is_file():
        raise FileNotFoundError(f'DDC zip missing: {paths["ddc_model"]}. Set paths.ddc_model or omit --decode.')
    idx_file = path / 'decode_index.npy'
    np.save(idx_file, ids)
    script = Path(__file__).with_name('decode_ddc.py')
    cmd = [python, str(script), '--latents', str(path / 'latents.npy'),
           '--indices', str(idx_file), '--out', str(smiles_file), '--repo', paths['official_repo'],
           '--model', paths['ddc_model'], '--seed', str(seed)]
    device = cfg.get('ddc_device') or paths.get('ddc_device')
    if device:
        cmd += ['--device', str(device)]
    subprocess.run(cmd, check=True)
    table = pd.read_csv(smiles_file, keep_default_na=False)
    if not np.array_equal(table['idx'].to_numpy(), ids):
        raise ValueError('Decoder output indices do not match the fixed decoding subset')
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True, help='Trusted refiner checkpoint')
    p.add_argument('--split', choices=['dev', 'test', 'train_subset'], default='dev')
    p.add_argument('--steps', default='0,1,4,6,8')
    p.add_argument('--attempts', type=int, default=1000)
    p.add_argument('--decode-limit', type=int, help='Per-pocket prefix cap; 0 skips DDC entirely')
    p.add_argument('--decode', action='store_true')
    p.add_argument('--seed', type=int)
    p.add_argument('--out', help='Override the results directory for this experiment')
    args = p.parse_args(argv)
    start = time.perf_counter()
    cfg = load_config(args.config)
    seed = cfg.get('seed', 0) if args.seed is None else args.seed
    seed_all(seed, cpu_threads=cfg.get('cpu_threads'))
    device = choose_device(cfg)
    steps = list(map(int, args.steps.split(',')))
    if not steps or min(steps) < 0 or len(set(steps)) != len(steps) or args.attempts <= 0:
        p.error('steps must be unique nonnegative integers and attempts must be positive')
    ec = cfg['eval']
    batch, subset = int(ec['batch_size']), int(ec['train_subset_pockets'])
    if min(batch, subset) <= 0:
        p.error('eval batch size and train-subset pocket count must be positive')
    cap = args.decode_limit if args.decode_limit is not None else ec.get('decode_limit')
    if cap is not None and cap < 0:
        p.error('decode-limit must be nonnegative')
    print(json.dumps({'config': cfg, 'device': str(device), 'seed': seed}, indent=2), flush=True)
    paths = cfg['paths']
    ck = torch.load(args.ckpt, map_location='cpu')
    if ck['config']['retrieval'] != cfg['retrieval']:
        raise ValueError('Retrieval settings must match training')
    if fingerprint([Path(paths['generator'])]) != ck['generator_fingerprint']:
        raise ValueError('Evaluation Generator checkpoint differs from training')
    pca = PCAState(ck['pca'], ck['config']['pca']['scale_floor']).to(device)
    models = build_models(len(pca.components), ck['config']['model']).to(device).eval()
    models.load_state_dict(ck['model'])
    ema = EMA(models, ck['config']['train']['ema_decay'])
    ema.load(ck['ema'])
    ema.copy_to_model()
    g = load_generator(paths['generator'], device)
    data = OfficialData(cfg, include_test=args.split == 'test')
    d_r = int(ck['config']['model'].get('d_r', 0))
    r_map, r_global = {}, np.zeros(11, np.float32)
    if d_r:
        rp = Path(paths['data_root']) / 'phase2' / 'r_mean.npz'
        rd = np.load(rp, allow_pickle=False)
        r_map = {str(k): v.astype(np.float32) for k, v in zip(rd['keys'], rd['r'])}
        r_global = rd['global_mean'].astype(np.float32) if 'global_mean' in rd.files else np.zeros(11, np.float32)
    prep = Path(paths['prepared'])
    prep.mkdir(parents=True, exist_ok=True)
    props = property_table(data.rows['train'], prep / 'props_train.csv')
    known = set(props['canonical'].iloc[data.train_pairs]) - {''}
    norm = tuple(ck['norm'][name].numpy() for name in ('pocket_mean', 'pocket_std'))
    bank = DonorBank(data, props, cfg['retrieval'], norm=norm)
    row_split, keys, groups, reps = eval_pockets(data, args.split, subset, seed)
    if not keys:
        raise ValueError('Evaluation has no target pockets')
    pocket_info = []
    for key in keys:
        if key not in reps:
            raise ValueError(f'No usable feature for target pocket {key}')
        row = reps[key]
        donors = bank.retrieve(key, data.pocket[row_split][row], exclude_self=args.split != 'test')
        if not len(donors):
            raise ValueError(f'No eligible donor for {key} in strict top-K; see retrieval.backfill_ineligible')
        pocket_info.append({'key': key, 'official_row': row, 'donor_rows': donors.tolist(),
                            'donor_attempts': np.bincount(np.arange(args.attempts) % len(donors),
                                                         minlength=len(donors)).tolist()})
    n = len(keys) * args.attempts
    n_decode = 0 if not args.decode else args.attempts if cap is None else min(cap, args.attempts)
    pocket_index = np.repeat(np.arange(len(keys), dtype=np.int32), args.attempts)
    attempt_index = np.tile(np.arange(args.attempts, dtype=np.int32), len(keys))
    decode_ids = np.flatnonzero(attempt_index < n_decode)
    out = Path(args.out) if args.out else Path(paths['results']) / f'{args.split}_{Path(args.ckpt).stem}_s{seed}'
    arm_dir = {s: out / f'steps_{s}' for s in steps}
    arrays = {}
    for s, path in arm_dir.items():
        path.mkdir(parents=True, exist_ok=True)
        arrays[s] = np.lib.format.open_memmap(path / 'latents.npy', mode='w+', dtype=np.float32, shape=(n, 512))
    picks, donor_rows = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32)
    with torch.inference_mode():
        for pid, row in enumerate(pocket_info):
            donors = np.asarray(row['donor_rows'])
            donor_by_attempt = donors[np.arange(args.attempts) % len(donors)]
            fp = torch.as_tensor(bank.standardize(data.pocket[row_split][row['official_row']]), device=device)
            z_rng, opt_rng = make_rng(device, seed, 20, pid), make_rng(device, seed, 21, pid)
            # Donor rotation makes every deterministic decode prefix balanced across donors.
            z_all = torch.randn((args.attempts, 512), device=device, generator=z_rng)
            for i in range(0, args.attempts, batch):
                j = min(i + batch, args.attempts)
                idx = slice(pid * args.attempts + i, pid * args.attempts + j)
                c = torch.as_tensor(np.asarray(data.cstar[donor_by_attempt[i:j]], dtype=np.float32), device=device)
                h0 = g(torch.cat((z_all[i:j], c), dim=1))
                x0 = pca.project(h0)
                features = fp.expand(len(c), -1)
                rvec = r_map.get(str(row['key']), r_global) if d_r else np.zeros(11, np.float32)
                r_t = torch.as_tensor(np.tile(rvec, (len(c), 1)), dtype=torch.float32, device=device)
                opt = choose_options(models['policy'], x0, features, cfg['options'], ck['options']['active'], opt_rng)
                picks[idx], donor_rows[idx] = opt.cpu().numpy(), donor_by_attempt[i:j]
                for s in steps:
                    arrays[s][idx] = refine(models['refiner'], pca, h0, x0, features, opt, s, r=r_t).cpu().numpy()
    for array in arrays.values():
        array.flush()
    print(f'Generated {n} attempts per arm across {len(keys)} pockets; elapsed={time.perf_counter()-start:.2f}s', flush=True)
    ref_latents = data.latent_reference(row_split)
    pooled_refs = ref_latents[np.concatenate([groups[k] for k in keys])]
    pooled = MMDReference(pooled_refs, seed)
    references = [MMDReference(ref_latents[groups[k]], seed + pid + 1, pooled.bandwidth)
                  for pid, k in enumerate(keys)]
    diagnostics = {}
    if args.split == 'dev':
        for name in ('dev_real_latents', 'dev_quick_real_latents'):
            file = data.root / 'dev_split' / f'{name}.npy'
            if file.is_file():
                diagnostics[name] = MMDReference(matrix(file, 512), seed)
    meta = dict(split=args.split, exploratory=args.split == 'test', seed=seed, step_arms=steps,
                ckpt=str(Path(args.ckpt).resolve()), ckpt_step=ck['step'], ema=True,
                total_attempts=n, attempts_per_pocket=args.attempts, n_decoded=len(decode_ids),
                decoded_per_pocket=n_decode, pocket_index=pocket_info, options=cfg['options'],
                active_options=ck['options']['active'], option_counts=np.bincount(picks, minlength=5).tolist(),
                retrieval=cfg['retrieval'], parameter_counts=ck['parameter_counts'],
                allocation='donors rotate by attempt index; with fewer than K eligible donors, redistribute evenly',
                option_sampling='one draw per attempt, shared across every Euler arm',
                diversity='exact mean pairwise Morgan radius-2 1024-bit Tanimoto distance within pocket',
                novelty='canonical SMILES exact non-membership against dev_split training rows, among unique valid',
                mmd='linear-time seeded RBF MMD² using all attempts; bandwidth from real-real squared distances',
                effective_rank='exp(entropy) of normalized eigenvalues of centered latent covariance')
    result = {'meta': meta, 'arms': {}}
    for s in steps:
        path, x = arm_dir[s], arrays[s]
        for name, value in (('pocket_index', pocket_index), ('attempt_index', attempt_index),
                            ('options', picks), ('donor_rows', donor_rows)):
            np.save(path / f'{name}.npy', value)
        decoded = decode_arm(path, cfg, args.decode, decode_ids, seed)
        decoded.insert(1, 'pocket_index', pocket_index[decode_ids])
        decoded.insert(2, 'attempt_index', attempt_index[decode_ids])
        decoded.insert(3, 'option', picks[decode_ids])
        decoded.insert(4, 'donor_row', donor_rows[decode_ids])
        molecules, fps = molecule_table(decoded, known)
        molecules.to_csv(path / 'molecules.csv', index=False)
        per = {}
        for pid, key in enumerate(keys):
            lo = pid * args.attempts
            per[key] = {'latent': latent_summary(x[lo:lo + args.attempts], references[pid]),
                        'molecular': molecular_summary(molecules[molecules['pocket_index'] == pid], fps)}
        agg = {'latent': latent_summary(x, pooled), 'molecular': molecular_summary(molecules)}
        div = [m['molecular']['diversity'] for m in per.values() if m['molecular']['diversity'] is not None]
        agg['molecular']['diversity'] = float(np.mean(div)) if div else None
        if diagnostics:
            agg['latent']['mmd2_diagnostics'] = {name: dict(mmd2=ref.score(x), n_real=len(ref.real),
                                                           bandwidth_squared=ref.bandwidth)
                                                 for name, ref in diagnostics.items()}
        result['arms'][str(s)] = {'aggregate': agg, 'per_pocket': per}
        write_json(path / 'meta.json', dict(meta, steps=s, n_decoded=len(molecules)))
        print(json.dumps({'steps': s, 'aggregate': agg}), flush=True)
    meta['seconds'] = time.perf_counter() - start
    write_json(out / 'results.json', result)
    print(f'Wrote {out / "results.json"}; elapsed={meta["seconds"]:.2f}s', flush=True)


if __name__ == '__main__':
    main()

"""Collect ten editing branches per start for trajectory-outcome learning.

Branches: HOLD; four "first move then HOLD" options; four committed options for all
Euler steps; one random sequence.  Endpoints are decoded with the frozen DDC.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import choose_device, load_config
from .metrics import molecule_table
from .model import HOLD
from .rollout import Phase1, decode_latents, euler_step

BRANCHES = ('hold', 'first0', 'first1', 'first2', 'first3',
            'fix0', 'fix1', 'fix2', 'fix3', 'random')
EDITED = tuple(range(1, 10))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoint(cfg, value):
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = Path(cfg['paths']['checkpoints']) / p
    if not p.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {p}')
    return p


def collect(cfg, keys_path, out, starts=64, steps=6, seed=0, checkpoint=None,
            threshold=0.75, force=False, split='train'):
    t0 = time.perf_counter()
    if checkpoint is not None:
        cfg['phase1_checkpoint'] = str(resolve_checkpoint(cfg, checkpoint))
    elif cfg.get('phase1_checkpoint'):
        cfg['phase1_checkpoint'] = str(resolve_checkpoint(cfg, cfg['phase1_checkpoint']))
    else:
        raise ValueError('Config has no phase1_checkpoint and --checkpoint was not given')

    spec = json.loads(Path(keys_path).read_text(encoding='utf-8'))
    keys = sorted(str(k) for k in spec['keys'])
    if len(keys) != len(set(keys)) or not keys:
        raise ValueError('keys must be unique and non-empty')

    device = choose_device(cfg)
    phase = Phase1(cfg, device)
    groups = phase.data.groups_for_keys(keys, split=split)
    missing = set(keys) - set(groups)
    if missing:
        raise KeyError(f'keys missing from {split} rows: {sorted(missing)[:5]}')

    h, x, f, rows, donors = phase.starts(keys, groups, attempts=starts, seed=seed, split=split)
    n = len(h)
    if n != len(keys) * starts:
        raise RuntimeError(f'expected {len(keys) * starts} starts, got {n}')

    rng = np.random.default_rng(np.random.SeedSequence([seed, 41]))
    actions = np.empty((n, len(BRANCHES), steps), dtype=np.int64)
    actions[:, 0, :] = HOLD
    for j in range(4):
        actions[:, 1 + j, 0] = j
        actions[:, 1 + j, 1:] = HOLD
    for j in range(4):
        actions[:, 5 + j, :] = j
    actions[:, 9, :] = rng.choice((*phase.active, HOLD), size=(n, steps))

    flat = actions.reshape(n * len(BRANCHES), steps)
    h_rep = h.repeat_interleave(len(BRANCHES), 0)
    x0 = x.repeat_interleave(len(BRANCHES), 0)
    fp = f.repeat_interleave(len(BRANCHES), 0)
    xt = x0.clone()
    with torch.no_grad():
        for step in range(steps):
            act = torch.as_tensor(flat[:, step], device=x0.device)
            xt, _ = euler_step(phase.models['refiner'], xt, x0, fp, act, step, steps)

    lat = phase.pca.update(h_rep, x0, xt).cpu().numpy()
    if not np.isfinite(lat).all():
        raise FloatingPointError('non-finite endpoint latents')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'outcomes.npz').exists() and not force:
        raise FileExistsError(f'{out}/outcomes.npz exists; use --force')

    decoded = decode_latents(out / 'decode', lat, np.arange(len(lat)), cfg, seed)
    mols, _ = molecule_table(decoded, phase.known)
    if len(mols) != len(lat):
        raise RuntimeError(f'decoded {len(mols)} rows for {len(lat)} latents')
    valid = mols['valid'].to_numpy(dtype=bool)
    qed = pd.to_numeric(mols['qed'], errors='coerce').to_numpy(dtype=np.float32)
    joint = valid & (qed >= float(threshold))

    b = len(BRANCHES)
    valid = valid.reshape(n, b)
    qed = qed.reshape(n, b)
    joint = joint.reshape(n, b)
    x_dim = xt.shape[-1]
    x0_np = x0.cpu().numpy().reshape(n, b, x_dim)
    final_x = xt.cpu().numpy().reshape(n, b, x_dim)
    disp = np.linalg.norm(final_x - x0_np, axis=2)
    norm0 = np.linalg.norm(x0_np[:, 0], axis=1)
    norm1 = np.linalg.norm(final_x, axis=2)

    key_of_row = phase.data.rows[split]['key'].to_numpy()
    start_keys = key_of_row[np.asarray(rows)]
    key_to_id = {k: i for i, k in enumerate(keys)}
    pocket_id = np.asarray([key_to_id[str(k)] for k in start_keys], dtype=np.int64)

    np.savez_compressed(
        out / 'outcomes.npz',
        start_id=np.arange(n, dtype=np.int64), pocket_id=pocket_id,
        pocket_key=np.asarray(keys, dtype=str), branch=np.tile(np.arange(b, dtype=np.int64), (n, 1)),
        actions=actions.astype(np.int8), valid=valid, qed=qed, joint=joint,
        disp=disp.astype(np.float32), norm0=norm0.astype(np.float32),
        norm1=norm1.astype(np.float32),
        x0=x.cpu().numpy().astype(np.float32), fp=f.cpu().numpy().astype(np.float16),
        branch_names=np.asarray(BRANCHES, dtype='<U8'), threshold=np.float32(threshold))
    meta = dict(
        config=str(cfg.get('_config_path', '')), checkpoint=cfg['phase1_checkpoint'],
        checkpoint_sha256=sha256(Path(cfg['phase1_checkpoint'])),
        split_dir=phase.data.split_dir, keys=str(keys_path), keys_sha256=spec.get('sha256'),
        n_pockets=len(keys), n_starts=n, starts_per_pocket=int(starts),
        steps=int(steps), branches=list(BRANCHES), threshold=float(threshold),
        seed=int(seed), device=str(device), ddc_device=str(cfg.get('ddc_device', 'cuda')),
        phase1_signature=str(phase.signature), seconds=round(time.perf_counter() - t0, 3),
    )
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for i, name in enumerate(BRANCHES):
        print(f'{name:7s} valid {valid[:, i].mean():.4f} joint {joint[:, i].mean():.4f} '
              f'disp {disp[:, i].mean():.3f}', flush=True)
    print(json.dumps({k: meta[k] for k in ('n_starts', 'starts_per_pocket', 'seconds')}), flush=True)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--keys', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--starts', type=int, default=64)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--threshold', type=float, default=0.75)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--split', choices=('train', 'test'), default='train')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    cfg['_config_path'] = str(Path(args.config).resolve())
    collect(cfg, args.keys, args.out, args.starts, args.steps, args.seed,
            args.checkpoint, args.threshold, args.force, args.split)


if __name__ == '__main__':
    main()

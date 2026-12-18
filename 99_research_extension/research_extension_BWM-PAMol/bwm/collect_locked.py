"""Collect the six locked-pocket branches with a frozen refiner and DDC-decode them.

Branches per start: four committed options (0..3, applied at every Euler step), the
all-HOLD path, and one random action sequence.  The endpoint latent is decoded with
the frozen DDC, so every branch gets a real molecular outcome (valid, QED, joint).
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

BRANCHES = ('fix0', 'fix1', 'fix2', 'fix3', 'hold', 'random')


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
            threshold=0.75, force=False):
    t0 = time.perf_counter()
    if checkpoint is not None:
        cfg['phase1_checkpoint'] = str(resolve_checkpoint(cfg, checkpoint))
    elif cfg.get('phase1_checkpoint'):
        cfg['phase1_checkpoint'] = str(resolve_checkpoint(cfg, cfg['phase1_checkpoint']))
    else:
        raise ValueError('Config has no phase1_checkpoint and --checkpoint was not given')

    locked = json.loads(Path(keys_path).read_text(encoding='utf-8'))
    keys = sorted(str(k) for k in locked['keys'])
    if len(keys) != len(set(keys)) or not keys:
        raise ValueError('locked keys must be unique and non-empty')

    device = choose_device(cfg)
    phase = Phase1(cfg, device)
    groups = phase.data.groups_for_keys(keys)
    missing = set(keys) - set(groups)
    if missing:
        raise KeyError(f'locked keys missing from train rows: {sorted(missing)[:5]}')

    h, x, f, rows, donors = phase.starts(keys, groups, attempts=starts, seed=seed, split='train')
    n = len(h)
    if n != len(keys) * starts:
        raise RuntimeError(f'expected {len(keys) * starts} starts, got {n}')

    rng = np.random.default_rng(np.random.SeedSequence([seed, 31]))
    actions = np.empty((n, len(BRANCHES), steps), dtype=np.int64)
    for b in range(4):
        actions[:, b, :] = b
    actions[:, 4, :] = HOLD
    actions[:, 5, :] = rng.choice((*phase.active, HOLD), size=(n, steps))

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
        raise FileExistsError(f'{out}/outcomes.npz exists; use --force to overwrite')

    decoded = decode_latents(out / 'decode', lat, np.arange(len(lat)), cfg, seed)
    mols, _ = molecule_table(decoded, phase.known)
    if len(mols) != len(lat):
        raise RuntimeError(f'decoded {len(mols)} rows for {len(lat)} latents')
    valid = mols['valid'].to_numpy(dtype=bool)
    qed = pd.to_numeric(mols['qed'], errors='coerce').to_numpy(dtype=np.float32)
    joint = valid & (qed >= float(threshold))

    valid = valid.reshape(n, len(BRANCHES))
    qed = qed.reshape(n, len(BRANCHES))
    joint = joint.reshape(n, len(BRANCHES))
    x_dim = xt.shape[-1]
    final_x = xt.cpu().numpy().reshape(n, len(BRANCHES), x_dim)
    x0_np = x0.cpu().numpy().reshape(n, len(BRANCHES), x_dim)
    disp = np.linalg.norm(final_x - x0_np, axis=2)
    norm0 = np.linalg.norm(x0_np[:, 0], axis=1)
    norm1 = np.linalg.norm(final_x, axis=2)

    key_of_row = phase.data.rows['train']['key'].to_numpy()
    start_keys = key_of_row[np.asarray(rows)]
    key_to_id = {k: i for i, k in enumerate(keys)}
    pocket_id = np.asarray([key_to_id[str(k)] for k in start_keys], dtype=np.int64)

    branch = np.tile(np.arange(len(BRANCHES), dtype=np.int64), (n, 1))
    option_first = actions[:, :, 0]
    np.savez_compressed(
        out / 'outcomes.npz', start_id=np.arange(n, dtype=np.int64), pocket_id=pocket_id,
        pocket_key=np.asarray(keys, dtype=str), branch=branch, option_first=option_first,
        valid=valid, qed=qed, joint=joint, disp=disp.astype(np.float32),
        norm0=norm0.astype(np.float32), norm1=norm1.astype(np.float32),
        final_x=final_x.astype(np.float32), branch_names=np.asarray(BRANCHES, dtype='<U8'),
        threshold=np.float32(threshold))
    meta = dict(
        config=str(cfg.get('_config_path', cfg.get('config', ''))),
        checkpoint=cfg['phase1_checkpoint'], checkpoint_sha256=sha256(Path(cfg['phase1_checkpoint'])),
        split_dir=phase.data.split_dir, v2_locked40=str(keys_path),
        v2_locked40_sha256=locked.get('sha256'), n_pockets=len(keys), n_starts=n,
        starts_per_pocket=int(starts), steps=int(steps), branches=list(BRANCHES),
        threshold=float(threshold), seed=int(seed), device=str(device),
        ddc_device=str(cfg.get('ddc_device', 'cuda')), phase1_signature=str(phase.signature),
        seconds=round(time.perf_counter() - t0, 3),
    )
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    for i, name in enumerate(BRANCHES):
        print(f'{name:6s} valid {valid[:, i].mean():.4f} joint {joint[:, i].mean():.4f} '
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
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    cfg['_config_path'] = str(Path(args.config).resolve())
    collect(cfg, args.keys, args.out, args.starts, args.steps, args.seed,
            args.checkpoint, args.threshold, args.force)


if __name__ == '__main__':
    main()

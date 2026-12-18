"""Sample a large candidate pool per test row and/or steer the DDC latent.

Modes
-----
plain     : h0 = G(z, c_donor), no guidance (baseline HOLD sampler)
propedit  : h = h0 + a * grad_h R_prop(h) with R_prop = penalties on (HA, LogP, QED)
            bounded by ||h-h0|| <= radius (in units of the latent std)

The pool is decoded with the frozen DDC (temp configurable) so an affinity
surrogate can later rank it.  Metrics are always computed on the *selected*
100 samples/pocket, never on the pool.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger

from .config import choose_device, load_config
from .metrics import molecule_table
from .rollout import Phase1, decode_latents
from .train_prop_heads import Heads

RDLogger.DisableLog('rdApp.*')


def load_prop_heads(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = Heads(512, 512, len(ck['names']))
    m.load_state_dict(ck['model'])
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return (m, ck['mu'].to(device), ck['sd'].to(device), ck['ymu'].to(device), ck['ysd'].to(device),
            ck['names'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--attempts', type=int, default=400, help='candidates per row')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--temp', type=float, default=0.0, help='DDC decode temperature')
    ap.add_argument('--guide', choices=['none', 'prop'], default='none')
    ap.add_argument('--prop-ckpt', default='/home/jiangtao/bwm-pamol/checkpoints/prop_heads.pt')
    ap.add_argument('--target-ha', type=float, default=29.0)
    ap.add_argument('--w-ha', type=float, default=1.0)
    ap.add_argument('--target-logp', type=float, default=3.1)
    ap.add_argument('--w-logp', type=float, default=0.2)
    ap.add_argument('--target-qed', type=float, default=0.79)
    ap.add_argument('--w-qed', type=float, default=0.2)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--radius', type=float, default=0.6, help='max ||delta|| / per-dim latent std')
    ap.add_argument('--rows', type=int, default=0, help='limit to the first N test rows (smoke)')
    ap.add_argument('--donors', type=int, default=0, help='retrieve this many donors (0 = bank.k)')
    ap.add_argument('--noise', type=float, default=0.0, help='latent noise scale (x per-dim std)')
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    device = choose_device(cfg)
    phase = Phase1(cfg, device)
    n_rows = len(phase.data.rows['test'])
    keys = phase.data.rows['test']['key'].to_numpy()

    heads = load_prop_heads(args.prop_ckpt, device) if args.guide == 'prop' else None
    if args.donors:
        phase.bank.k = max(phase.bank.k, args.donors)
    t0 = time.perf_counter()
    parts, row_parts = [], []
    row_ids = range(n_rows) if not args.rows else range(min(args.rows, n_rows))
    for row in row_ids:
        raw = phase.data.pocket['test'][row]
        key = str(keys[row])
        donors = phase.bank.retrieve(key, raw, exclude_self=True)
        if not len(donors):
            raise RuntimeError(f'no donor for {key}')
        if args.donors:
            donors = donors[:args.donors]
        ids = donors[np.arange(args.attempts) % len(donors)]
        # different z seed per row so pools are not shared
        gen = torch.Generator(device=device).manual_seed(args.seed * 100003 + row)
        c = torch.as_tensor(phase.data.cstar[ids], dtype=torch.float32, device=device)
        z = torch.randn(c.shape, generator=gen, device=device)
        with torch.no_grad():
            h = phase.g(torch.cat((z, c), 1))
        if args.noise:
            n = torch.randn(h.shape, generator=gen, device=device)
            h = h + args.noise * h.std(0, keepdim=True) * n
        if heads is not None:
            model, mu, sd, ymu, ysd = heads[:5]
            h0 = h.clone()
            scale = h0.std(0, keepdim=True).clamp_min(1e-6)
            for _ in range(args.steps):
                hv = h.detach().requires_grad_(True)
                pred = model((hv - mu) / sd) * ysd + ymu
                ha, logp, qed = pred[:, 0], pred[:, 1], pred[:, 2]
                reward = (args.w_ha * ((ha - args.target_ha) / 6.0) ** 2
                          - args.w_logp * torch.tanh((logp - args.target_logp) / 0.8)
                          - args.w_qed * torch.tanh((qed - args.target_qed) / 0.1))
                grad = torch.autograd.grad(reward.sum(), hv)[0]
                h = h.detach() - args.lr * grad * scale
                d = h - h0
                norm = d.norm(dim=1, keepdim=True) / (scale.norm(dim=1, keepdim=True))
                h = h0 + d * (args.radius / norm.clamp_min(args.radius))
        parts.append(h)
        row_parts.extend([row] * args.attempts)
        if row == 0:
            print(f'first row done in {time.perf_counter()-t0:.1f}s', flush=True)
    lat = torch.cat(parts).cpu().numpy()
    rows = np.asarray(row_parts)
    print(f'{len(lat)} candidates over {n_rows} rows, {time.perf_counter()-t0:.1f}s', flush=True)
    out = Path(args.out)
    decoded = decode_latents(out / 'decode', lat, np.arange(len(lat)), cfg, args.seed, temp=args.temp)
    mols, _ = molecule_table(decoded, phase.known)
    mols['row'] = rows
    mols['key'] = keys[rows]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'pool_latents.npy', lat)
    np.save(out / 'pool_rows.npy', rows)
    mols.to_csv(out / 'pool_molecules.csv', index=False)
    (out / 'meta.json').write_text(json.dumps(vars(args), indent=1))
    print('valid', int(mols['valid'].sum()), '/', len(mols), flush=True)


if __name__ == '__main__':
    main()

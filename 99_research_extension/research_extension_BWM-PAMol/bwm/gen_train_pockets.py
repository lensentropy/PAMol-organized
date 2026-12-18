"""Generate 100 HOLD samples per training pocket (for surrogate training data).

Unlike eval_paper_protocol this samples *training* pockets with leave-one-pocket-out
donors, so the decoded molecules can be docked on A8 to give (pocket, latent) -> Vina
labels for an affinity surrogate.  No selection, no oracle: this is the plain
retrieval + frozen-G + DDC decode path.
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

RDLogger.DisableLog('rdApp.*')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pockets', type=int, default=300)
    ap.add_argument('--attempts', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    device = choose_device(cfg)
    phase = Phase1(cfg, device)
    keys_all = np.array(sorted(phase.data.train_groups))
    rng = np.random.default_rng(args.seed)
    keys = keys_all[rng.permutation(len(keys_all))[:args.pockets]]
    reps = phase.data.representatives('train', phase.data.train_groups)
    t0 = time.perf_counter()
    h0_parts, row_parts, key_parts = [], [], []
    for key in keys:
        row = reps[key]
        raw = phase.data.pocket['train'][row]
        donors = phase.bank.retrieve(str(key), raw, exclude_self=True)
        if not len(donors):
            continue
        ids = donors[np.arange(args.attempts) % len(donors)]
        c = torch.as_tensor(np.asarray(phase.data.cstar[ids], dtype=np.float32), device=device)
        z = torch.randn(c.shape, generator=torch.Generator(device=device).manual_seed(
            args.seed * 100003 + int(row)), device=device)
        h0 = phase.g(torch.cat((z, c), 1))
        h0_parts.append(h0)
        row_parts.extend([int(row)] * args.attempts)
        key_parts.extend([str(key)] * args.attempts)
    h0 = torch.cat(h0_parts)
    row_ids = np.asarray(row_parts)
    print(f'{len(h0)} starts over {len(keys)} pockets, gen {time.perf_counter()-t0:.1f}s', flush=True)
    out = Path(args.out)
    decoded = decode_latents(out / 'decode', h0.cpu().numpy(), np.arange(len(h0)), cfg, args.seed)
    mols, _ = molecule_table(decoded, phase.known)
    mols['row'] = row_ids
    mols['key'] = key_parts
    out.mkdir(parents=True, exist_ok=True)
    mols.to_csv(out / 'molecules.csv', index=False)
    print('valid', int(mols['valid'].sum()), '/', len(mols), flush=True)
    (out / 'meta.json').write_text(json.dumps(dict(pockets=len(keys), attempts=args.attempts,
                                                   seed=args.seed), indent=1))


if __name__ == '__main__':
    main()

"""Official-47 paper-protocol generation: 100 samples/pocket, HOLD vs v2 policy.

Computes the six docking-independent paper metrics (validity, QED, SA normalized,
LogP, Lipinski, Diversity, Time).  Saves per-molecule CSV and a docking pair list.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

from .config import choose_device, load_config
from .model import HOLD
from .metrics import molecule_table
from .rollout import Phase1, decode_latents, euler_step
from .traj_outcome import OutcomeHead

RDLogger.DisableLog('rdApp.*')
BRANCHES = ('hold', 'first0', 'first1', 'first2', 'first3', 'fix0', 'fix1', 'fix2', 'fix3', 'random')


def diversity(mols):
    if len(mols) < 2:
        return 0.0
    div = total = 0
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024) for m in mols]
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            div += 1 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
            total += 1
    return div / total if total else 0.0


def load_models(paths):
    models = []
    for p in paths:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = OutcomeHead(use_fp=ck['use_fp'], use_actions=ck['use_actions'])
        m.load_state_dict(ck['model'])
        m.eval()
        models.append((m, np.asarray(ck['x_mean']), np.asarray(ck['x_scale'])))
    return models


@torch.no_grad()
def predict(models, x0, actions):
    n, b = actions.shape[:2]
    xr = np.repeat(x0, b, axis=0)
    ar = actions.reshape(n * b, actions.shape[-1])
    p = []
    for model, mu, sd in models:
        z = (xr - mu) / sd
        out = model(torch.as_tensor(z, dtype=torch.float32),
                    torch.zeros(len(z), 768), torch.as_tensor(ar, dtype=torch.int64))
        p.append(torch.sigmoid(out[..., 0]).numpy().reshape(n, b))
    return np.mean(p, 0)


def metric_row(mols, arm, row, key):
    mols = mols.reset_index(drop=True)
    valid = mols['valid'].to_numpy(dtype=bool)
    qed = mols['qed'].to_numpy(dtype=float)
    sa = mols['sa'].to_numpy(dtype=float)
    logp = mols['logp'].to_numpy(dtype=float)
    lip = mols['lipinski'].to_numpy(dtype=float)
    return dict(arm=arm, row=int(row), key=str(key), n=len(mols), valid=int(valid.sum()),
                validity=float(valid.mean()) if len(mols) else None,
                qed=float(np.nanmean(qed)) if np.isfinite(qed).any() else None,
                sa_raw=float(np.nanmean(sa)) if np.isfinite(sa).any() else None,
                sa_norm=float(np.nanmean((10 - sa) / 9)) if np.isfinite(sa).any() else None,
                logp=float(np.nanmean(logp)) if np.isfinite(logp).any() else None,
                lipinski=float(np.nanmean(lip)) if np.isfinite(lip).any() else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--attempts', type=int, default=100)
    ap.add_argument('--steps', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threshold', type=float, default=0.75)
    ap.add_argument('--policy', choices=('model', 'hold', 'first0', 'fix0', 'random'), default='model')
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    device = choose_device(cfg)
    phase = Phase1(cfg, device)
    n_rows = len(phase.data.rows['test'])
    keys = phase.data.rows['test']['key'].to_numpy()
    rows = np.arange(n_rows)
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()

    h0_parts, x0_parts, fp_parts, row_parts = [], [], [], []
    for row in rows:
        raw = phase.data.pocket['test'][row]
        key = str(keys[row])
        donors = phase.bank.retrieve(key, raw, exclude_self=True)
        if not len(donors):
            raise RuntimeError(f'no donor for {key}')
        ids = donors[np.arange(args.attempts) % len(donors)]
        c = torch.as_tensor(np.asarray(phase.data.cstar[ids], dtype=np.float32), device=device)
        z = torch.randn(c.shape, generator=torch.Generator(device=device).manual_seed(args.seed * 100003 + int(row)), device=device)
        h0 = phase.g(torch.cat((z, c), 1))
        h0_parts.append(h0)
        x0_parts.append(phase.pca.project(h0))
        fp_parts.append(torch.as_tensor(phase.bank.standardize(raw), device=device).expand(args.attempts, -1))
        row_parts.extend([row] * args.attempts)
    h0 = torch.cat(h0_parts)
    x0 = torch.cat(x0_parts)
    fp = torch.cat(fp_parts)
    row_ids = np.asarray(row_parts)
    n = len(h0)
    hold_gen = time.perf_counter() - t0
    print(f'{n} starts over {n_rows} test rows; generation {hold_gen:.1f}s', flush=True)

    # Baseline: HOLD only.
    t1 = time.perf_counter()
    decoded = decode_latents(Path(args.out) / 'decode_hold', h0.cpu().numpy(), np.arange(n), cfg, args.seed)
    hold_mols, _ = molecule_table(decoded, phase.known)
    hold_decode = time.perf_counter() - t1
    hold_mols['row'] = row_ids
    hold_mols['key'] = keys[row_ids]

    # v2: ten branches, outcome-head selection.
    t2 = time.perf_counter()
    actions = np.empty((n, len(BRANCHES), args.steps), dtype=np.int64)
    actions[:, 0, :] = HOLD
    for j in range(4):
        actions[:, 1 + j, 0] = j
        actions[:, 1 + j, 1:] = HOLD
    for j in range(4):
        actions[:, 5 + j, :] = j
    actions[:, 9, :] = rng.choice((*phase.active, HOLD), size=(n, args.steps))
    flat = actions.reshape(n * len(BRANCHES), args.steps)
    x0r = x0.repeat_interleave(len(BRANCHES), 0)
    fpr = fp.repeat_interleave(len(BRANCHES), 0)
    h0r = h0.repeat_interleave(len(BRANCHES), 0)
    xt = x0r.clone()
    with torch.no_grad():
        for step in range(args.steps):
            act = torch.as_tensor(flat[:, step], device=device)
            xt, _ = euler_step(phase.models['refiner'], xt, x0r, fpr, act, step, args.steps)
    lat = phase.pca.update(h0r, x0r, xt).cpu().numpy()
    if args.policy == 'model':
        models = load_models(args.models)
        p = predict(models, x0.cpu().numpy(), actions)
        sel = p.argmax(1)
    else:
        sel = np.full(n, {'hold': 0, 'first0': 1, 'fix0': 5, 'random': 9}[args.policy])
    chosen = lat[np.arange(n) * len(BRANCHES) + sel]
    v2_gen = time.perf_counter() - t2
    t3 = time.perf_counter()
    decoded = decode_latents(Path(args.out) / 'decode_v2', chosen, np.arange(n), cfg, args.seed)
    v2_mols, _ = molecule_table(decoded, phase.known)
    v2_decode = time.perf_counter() - t3
    v2_mols['row'] = row_ids
    v2_mols['key'] = keys[row_ids]

    # Paper-style aggregates over valid molecules; diversity per row then mean.
    def summarize(mols, arm, gen_sec, decode_sec):
        rows_m = []
        divs = []
        for row in rows:
            sub = mols[mols['row'] == row].reset_index(drop=True)
            rows_m.append(metric_row(sub, arm, row, keys[row]))
            ok = [Chem.MolFromSmiles(s) for s, v in zip(sub['smiles'], sub['valid']) if v]
            ok = [m for m in ok if m is not None]
            divs.append(diversity(ok))
        agg = {}
        for name in ('qed', 'sa_raw', 'sa_norm', 'logp', 'lipinski', 'validity'):
            vals = [r[name] for r in rows_m if r[name] is not None]
            agg[name] = float(np.mean(vals)) if vals else None
        agg['diversity'] = float(np.mean(divs)) if divs else None
        agg['n_rows'] = len(rows_m)
        agg['n_molecules'] = int(sum(r['n'] for r in rows_m))
        agg['n_valid'] = int(sum(r['valid'] for r in rows_m))
        agg['generation_seconds_total'] = round(gen_sec, 1)
        agg['generation_seconds_per_100'] = round(gen_sec / len(rows) * 100 / args.attempts, 2)
        agg['decode_seconds_total'] = round(decode_sec, 1)
        return agg, rows_m

    hold_agg, hold_rows = summarize(hold_mols, 'HOLD', hold_gen, hold_decode)
    v2_agg, v2_rows = summarize(v2_mols, 'v2', v2_gen, v2_decode)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hold_mols.to_csv(out / 'molecules_hold.csv', index=False)
    v2_mols.to_csv(out / 'molecules_v2.csv', index=False)
    summary = dict(args=vars(args), n_rows=n_rows, n_starts=n, hold=hold_agg, v2=v2_agg,
                   hold_rows=hold_rows, v2_rows=v2_rows,
                   branch_counts={BRANCHES[i]: int((sel == i).sum()) for i in range(len(BRANCHES))})
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'hold': hold_agg, 'v2': v2_agg, 'branch_counts': summary['branch_counts']},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == '__main__':
    main()

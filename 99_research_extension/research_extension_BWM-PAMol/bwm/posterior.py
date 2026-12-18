"""Empirical-Bayes interaction-hypothesis posterior conditioned on receptor evidence.

q(r | E) = sum_i omega_i delta(r_i),  omega ~ Dirichlet(alpha * p_global + n_eff * w_i)
where w_i is an RBF kernel weight on receptor-only evidence E and r_i are observed
contact profiles from training complexes.  This is a predictive distribution over
plausible contact profiles, not a claim about a unique binding mode.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .interactions import CHANNELS


def standardize(train, *others):
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return [(x - mu) / sd for x in (train, *others)], mu, sd


def kernel_weights(query, train, bandwidth):
    d2 = ((train - query) ** 2).sum(1)
    w = np.exp(-d2 / (2 * bandwidth ** 2))
    s = w.sum()
    return w / s if s > 0 else np.full(len(train), 1 / len(train))


def energy_score(samples, observed):
    # samples (S,K), observed (K,)
    a = np.linalg.norm(samples - observed, axis=1).mean()
    b = np.linalg.norm(samples[:, None, :] - samples[None, :, :], axis=-1).mean()
    return float(a - 0.5 * b)


def ece(prob, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if m.any():
            total += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(total)


def evaluate(train_prof, train_ev, test_prof, test_ev, seed=0, samples=200, alpha=0.5):
    # One bandwidth from the median training pairwise evidence distance.
    if len(train_ev) > 1:
        idx = np.random.default_rng(seed).choice(len(train_ev), min(len(train_ev), 512), replace=False)
        x = train_ev[idx]
        d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
        h = float(np.sqrt(np.median(d2[np.triu_indices(len(x), 1)])))
        h = max(h, 1e-3)
    else:
        h = 1.0
    rng = np.random.default_rng(seed)
    global_prob = (train_prof > 0).mean(0)
    global_pred = global_prob
    rows = []
    for i in range(len(test_prof)):
        w = kernel_weights(test_ev[i], train_ev, h)
        n_eff = 1.0 / np.sum(w ** 2)
        global_w = np.full(len(train_prof), 1.0 / len(train_prof))
        mix = alpha * global_w + (1 - alpha) * w
        mix = mix / mix.sum()
        ids = rng.choice(len(train_prof), size=samples, p=mix)
        post = train_prof[ids]
        p = (post > 0).mean(0)
        y = test_prof[i]
        ybin = (y > 0).astype(float)
        rows.append(dict(
            key=None,
            brier=float(((p - ybin) ** 2).mean()),
            ece=ece(p, ybin),
            energy=energy_score(post, y),
            entropy=float(-(mix * np.log(mix + 1e-12)).sum()),
            n_eff=float(n_eff),
            mean_l1=float(np.abs(post - post[:, None, :]).sum(-1).mean()),
            global_energy=energy_score(train_prof[rng.choice(len(train_prof), samples)], y),
            global_brier=float(((global_pred - ybin) ** 2).mean()),
        ))
    return rows, h


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default='/root/autodl-tmp/BWM_PAMol/data')
    ap.add_argument('--profiles', default='/root/autodl-tmp/BWM_PAMol/data/phase2/profiles.npz')
    ap.add_argument('--out', default='/root/autodl-tmp/BWM_PAMol/results/phase2_posterior.json')
    ap.add_argument('--samples', type=int, default=200)
    ap.add_argument('--alpha', type=float, default=0.5)
    args = ap.parse_args()
    d = np.load(args.profiles, allow_pickle=False)
    keys, prof, ev = d['keys'], d['profile'], d['evidence']
    split = json.loads((Path(args.data) / 'dev_split' / 'dev_split.json').read_text())
    test_keys = set(split['official_test_pockets'])
    is_test = np.array([k in test_keys for k in keys])
    # Group by pocket: at most one profile per pocket in the fit set to avoid
    # a highly populated pocket dominating the empirical prior.
    train_idx, seen = [], set()
    for i, k in enumerate(keys):
        if not is_test[i] and k not in seen:
            seen.add(k)
            train_idx.append(i)
    test_idx = [i for i in range(len(keys)) if is_test[i]]
    train_idx, test_idx = np.array(train_idx), np.array(test_idx)
    tr_p, te_p = prof[train_idx].astype(np.float64), prof[test_idx].astype(np.float64)
    (tr_e, te_e), mu, sd = standardize(ev[train_idx].astype(np.float64), ev[test_idx].astype(np.float64))
    rows, h = evaluate(tr_p, tr_e, te_p, te_e, samples=args.samples, alpha=args.alpha)
    for row, i in zip(rows, test_idx):
        row['key'] = str(keys[i])
    summary = dict(
        n_train_pockets=int(len(np.unique(keys[train_idx]))), n_test_pockets=int(len(np.unique(keys[test_idx]))),
        n_train_profiles=int(len(train_idx)), n_test_profiles=int(len(test_idx)),
        channels=CHANNELS, bandwidth=float(h), alpha=args.alpha, samples=args.samples,
        posterior={k: float(np.mean([r[k] for r in rows])) for k in
                   ('brier', 'ece', 'energy', 'entropy', 'n_eff', 'mean_l1')},
        global_prior={k: float(np.mean([r[k] for r in rows])) for k in ('global_brier', 'global_energy')},
        per_pocket=rows,
        caveat='Profiles are coarse structural summaries from a single pose per pocket; '
               'they are not experimental binding modes. A one-ligand pocket cannot establish '
               'within-pocket multimodality.',
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ('n_train_pockets', 'n_test_pockets', 'posterior',
                                               'global_prior', 'bandwidth')}, indent=1))


if __name__ == '__main__':
    main()

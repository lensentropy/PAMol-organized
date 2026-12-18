"""Posterior-mean interaction profile r for each pocket.

r is the mean of the empirical-Bayes posterior over training profiles:
  q(r|E) = sum_i omega_i delta(r_i), omega ~ Dirichlet(alpha*p_global + (1-alpha)*w(E))
For training pockets we leave the pocket itself out to avoid label leakage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .posterior import kernel_weights, standardize


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default='/root/autodl-tmp/BWM_PAMol/data')
    ap.add_argument('--out', default='/root/autodl-tmp/BWM_PAMol/data/phase2/r_mean.npz')
    ap.add_argument('--bandwidth', type=float, default=4.589729611645642)
    ap.add_argument('--alpha', type=float, default=.5)
    args = ap.parse_args()
    d = np.load(Path(args.data) / 'phase2' / 'profiles.npz', allow_pickle=False)
    keys, prof, ev = d['keys'].astype(str), d['profile'].astype(np.float64), d['evidence'].astype(np.float64)
    split = json.loads((Path(args.data) / 'dev_split' / 'dev_split.json').read_text())
    test_keys = set(split['official_test_pockets'])
    seen, train_idx = set(), []
    for i, k in enumerate(keys):
        if k in test_keys or k in seen:
            continue
        seen.add(k)
        train_idx.append(i)
    train_idx = np.asarray(train_idx)
    std, mu, sd = standardize(ev[train_idx])
    tr_ev = std[0]
    global_mean = prof[train_idx].mean(0)
    r_by_key, split_by_key = {}, {}
    for i, k in enumerate(keys):
        if k in r_by_key:
            continue
        qev = (ev[i] - mu) / sd
        w = kernel_weights(qev, tr_ev, args.bandwidth)
        if k not in test_keys:
            # leave-one-out: zero the self weight, renormalize
            self_rows = np.flatnonzero(keys[train_idx] == k)
            if len(self_rows):
                w = w.copy()
                w[self_rows] = 0.
                if w.sum() <= 0:
                    w = np.full(len(w), 1 / len(w))
                else:
                    w = w / w.sum()
        mix = args.alpha * np.full(len(w), 1 / len(w)) + (1 - args.alpha) * w
        mix = mix / mix.sum()
        r_by_key[k] = (mix @ prof[train_idx]).astype(np.float32)
        split_by_key[k] = 'test' if k in test_keys else 'train'
    np.savez(args.out, keys=np.array(list(r_by_key)), r=np.stack(list(r_by_key.values())),
             split=np.array([split_by_key[k] for k in r_by_key]), global_mean=global_mean.astype(np.float32))
    print('wrote', args.out, 'keys', len(r_by_key), 'dim', global_mean.shape)


if __name__ == '__main__':
    main()

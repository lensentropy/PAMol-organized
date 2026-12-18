"""Oracle best-of-branch trajectory distillation from the existing WM rollouts.

This is a controlled upper-bound experiment, not the MPC teacher:
for each retrieval start, pick the branch with the best decoded terminal
(valid & QED>=0.75, tie-break QED), then behavior-clone its option sequence.
It tests whether the StudentPolicy can improve the generator when the teacher
actually has an advantage over HOLD.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from .config import choose_device, load_config, seed_all, write_json
from .distill import StudentPolicy, fit_policy
from .model import HOLD
from .rollout import Phase1
from .train_generator import atomic_save


def build_teacher(dataset, sensitivity=2., minimum=.25, maximum=3.):
    z = np.load(dataset)
    steps = int(z['step'].max()) + 1
    starts = np.unique(z['start_id'])
    rows = []
    for s in starts:
        mask = z['start_id'] == s
        # One representative row per trajectory (terminal labels repeat over steps).
        trajs = np.unique(z['traj_id'][mask])
        reps = np.asarray([np.flatnonzero((z['traj_id'] == t) & (z['step'] == 0))[0] for t in trajs])
        term = z['terminal'][reps]
        reward = np.where(term[:, 0] == 0, 0., np.nan_to_num(term[:, 4], nan=0.))
        qed = np.nan_to_num(term[:, 1], nan=0.)
        order = np.lexsort((-qed, -reward))
        best = reps[order[0]]
        # The all-HOLD branch is the reference for the advantage weight.
        hold = None
        for t in trajs:
            idx = np.flatnonzero((z['traj_id'] == t) & (z['step'] == 0))[0]
            opts = z['option'][z['traj_id'] == t]
            if len(opts) and np.all(opts == HOLD):
                hold = idx
                break
        hold_r = 0. if hold is None else float(reward[list(reps).index(hold)])
        best_r = float(reward[list(reps).index(best)])
        adv = best_r - hold_r
        weight = float(np.clip(1 + sensitivity * adv, minimum, maximum))
        sel = np.flatnonzero((z['traj_id'] == z['traj_id'][best]) & (z['step'] >= 0))
        # keep steps in order
        sel = sel[np.argsort(z['step'][sel])]
        for i in sel:
            rows.append((z['x_t'][i], z['x0'][i], z['fp'][i], z['t'][i], z['option'][i],
                         weight, adv, z['pocket_id'][i]))
    arr = {k: np.stack([r[j] for r in rows]) for j, k in enumerate(
        ('x_t', 'x0', 'fp', 't', 'action', 'weight', 'advantage', 'pocket_id'))}
    arr['action'] = arr['action'].astype(np.int64)
    return arr, steps


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/wm.yaml')
    p.add_argument('--dataset', default='results/wm_rollout/dataset.npz')
    p.add_argument('--out', default='wm_oracle_distill')
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg['seed']
    seed_all(seed, cpu_threads=cfg.get('cpu_threads'))
    device = choose_device(cfg)
    data, steps = build_teacher(Path(args.dataset))
    out = Path(cfg['paths']['results']) / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'teacher.npz', **data)
    phase = Phase1(cfg, device)
    prior = phase.models['policy']
    base = StudentPolicy(data['x0'].shape[-1], data['fp'].shape[-1], prior.layers[0].out_features, prior=prior)
    ckpt = Path(cfg['paths']['checkpoints'])
    for name, weighted in [('oracle_bc', False), ('oracle_distilled', True)]:
        model, losses = fit_policy(copy.deepcopy(base), data, cfg['distill'], device, seed + 90,
                                   weighted=weighted, allowed=(*phase.active, HOLD))
        atomic_save(dict(policy=model.state_dict(), architecture=model.architecture, weighted=weighted,
                         refiner_signature=phase.signature, steps=steps, active_options=phase.active,
                         seed=seed, teacher='oracle_best_branch'), ckpt / f'wm_{name}.pt')
        write_json(out / f'{name}_train.json', dict(train_history=losses, weighted=weighted,
                                                    n_decisions=len(data['action']),
                                                    advantage_mean=float(np.mean(data['advantage']))))
    write_json(out / 'teacher_metrics.json', dict(n_decisions=len(data['action']), steps=steps,
                                                  advantage_mean=float(np.mean(data['advantage'])),
                                                  positive=int((data['advantage'] > 0).sum()),
                                                  negative=int((data['advantage'] < 0).sum())))
    print('wrote', out, 'decisions', len(data['action']), 'advantage', float(np.mean(data['advantage'])))


if __name__ == '__main__':
    main()

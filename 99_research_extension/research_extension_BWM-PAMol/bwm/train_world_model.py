"""Fit and evaluate a pocket-bootstrapped world-model ensemble."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import choose_device, load_config, seed_all, write_json
from .model import HOLD
from .world_model import OUTCOMES, WorldModel


TENSOR_FIELDS = ('x_t', 'x0', 'fp', 'option', 't', 'x_next', 'terminal', 'terminal_mask',
                 'immediate', 'immediate_mask')


def load_dataset(path):
    with np.load(path, allow_pickle=False) as f:
        keep = (*TENSOR_FIELDS, 'pocket_id', 'val', 'traj_id', 'step', 'start_id',
                'feature_mean', 'feature_std', 'refiner_signature', 'qed_threshold')
        return {key: f[key] for key in keep}


def checked_split(data):
    n = len(data['x_t'])
    if n < 2 or any(len(data[key]) != n for key in (*TENSOR_FIELDS, 'val', 'pocket_id', 'traj_id', 'step', 'start_id')):
        raise ValueError('Inconsistent rollout row counts')
    val = np.asarray(data['val'], dtype=bool)
    if not val.any() or val.all() or np.intersect1d(data['pocket_id'][val], data['pocket_id'][~val]).size:
        raise ValueError('WM train and validation must be nonempty and disjoint by pocket')
    if not np.all(np.isfinite(data['x_next'])) or not np.isfinite(data['x_t']).all():
        raise ValueError('Non-finite latent transition')
    return val


def tensor_data(data, device):
    return {key: torch.as_tensor(data[key], device=device,
                                dtype=torch.long if key == 'option' else torch.float32) for key in TENSOR_FIELDS}


def fit(data, arch, cfg, device, seed):
    val = checked_split(data)
    if 'qed_threshold' in data and abs(float(data['qed_threshold']) - arch.get('qed_threshold', .75)) > 1e-6:
        raise ValueError('Dataset and WM QED thresholds differ')
    model = WorldModel(x_dim=data['x_t'].shape[-1], fp_dim=data['fp'].shape[-1], **arch).to(device)
    t = tensor_data(data, device)
    tr = torch.as_tensor(~val, device=device)
    dy = t['x_next'] - t['x_t']
    model.x_mean.copy_(t['x_t'][tr].mean(0))
    model.x_scale.copy_(t['x_t'][tr].std(0, unbiased=False).clamp_min(.1))
    model.delta_scale.copy_(dy[tr].square().mean(0).sqrt().clamp_min(.05))
    for key in ('feature_mean', 'feature_std'):
        model.get_buffer(key).copy_(torch.as_tensor(data[key], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg.get('weight_decay', .001))
    rng = np.random.default_rng(seed)
    pockets = np.unique(data['pocket_id'][~val])
    by_pocket = {p: np.flatnonzero(data['pocket_id'] == p) for p in pockets}
    boot = [np.concatenate([by_pocket[p] for p in rng.choice(pockets, len(pockets), replace=True)])
            for _ in model.members]
    # Pairwise branch-ranking pairs from initial transitions of the same start.
    rank_weight = float(cfg.get('rank_weight', 0.))
    pair_i = pair_j = pair_sign = np.zeros(0, dtype=np.int64)
    if rank_weight:
        step0 = np.flatnonzero((data['step'] == 0) & (~val))
        term = data['terminal'][step0]
        reward = np.where(term[:, 0] == 0, 0., np.nan_to_num(term[:, 4], nan=0.))
        groups = data['start_id'][step0]
        pi, pj, ps = [], [], []
        for g in np.unique(groups):
            ids = np.flatnonzero(groups == g)
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    d = reward[ids[a]] - reward[ids[b]]
                    if d != 0:
                        pi.append(step0[ids[a]])
                        pj.append(step0[ids[b]])
                        ps.append(1 if d > 0 else -1)
        pair_i, pair_j, pair_sign = np.asarray(pi, np.int64), np.asarray(pj, np.int64), np.asarray(ps, np.int64)
    batch, epochs = cfg['batch_size'], cfg['epochs']
    if min(batch, epochs) < 1:
        raise ValueError('WM training requires positive batch size and epochs')
    history = []
    for _ in range(epochs):
        orders = [rng.permutation(ids) for ids in boot]
        weighted_loss = total = 0
        for i in range(0, max(map(len, orders)), batch):
            optimizer.zero_grad(set_to_none=True)
            summed, n = 0., 0
            for m, order in enumerate(orders):
                ids = torch.as_tensor(order[i:i + batch], device=device)
                if not len(ids):
                    continue
                pred = model.member(m, *(t[k][ids] for k in TENSOR_FIELDS[:5]))
                loss = model.loss(pred, dy[ids], *(t[k][ids] for k in TENSOR_FIELDS[6:]),
                                  outcome_weight=cfg.get('terminal_weight', 1.),
                                  immediate_weight=cfg.get('immediate_weight', 1.))
                if rank_weight and len(pair_i):
                    q = rng.integers(0, len(pair_i), min(256, len(pair_i)))
                    ai = torch.as_tensor(pair_i[q], device=device)
                    aj = torch.as_tensor(pair_j[q], device=device)
                    sg = torch.as_tensor(pair_sign[q], dtype=torch.float32, device=device)
                    ui = model.properties(model.member(m, *(t[k][ai] for k in TENSOR_FIELDS[:5]))[1])
                    uj = model.properties(model.member(m, *(t[k][aj] for k in TENSOR_FIELDS[:5]))[1])
                    ui = ui[:, 0] * ui[:, 4]
                    uj = uj[:, 0] * uj[:, 4]
                    loss = loss + rank_weight * F.softplus(-(ui - uj) * sg).mean()
                summed = summed + len(ids) * loss
                n += len(ids)
            loss = summed / n
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite WM loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            weighted_loss += float(loss.detach()) * n
            total += n
        history.append(weighted_loss / total)
    return model.eval(), history


def rmse(a, b):
    return float((a - b).square().mean().sqrt())


def brier(p, y):
    return float((p - y).square().mean()) if len(y) else None


def outcome_metrics(pred, y, mask):
    metrics = {}
    for i, name in enumerate(OUTCOMES):
        idx = mask[:, i].bool() & torch.isfinite(y[:, i])
        p, actual = pred[idx, i], y[idx, i]
        metrics[name] = dict(n=len(p), mae=float((p - actual).abs().mean()) if len(p) else None)
        if name in ('valid', 'qed_hit'):
            metrics[name]['brier'] = brier(p, actual)
    idx = mask[:, 0].bool() & ((y[:, 0] == 0) | mask[:, 4].bool())
    joint = pred[:, 0] * pred[:, 4]
    actual = torch.where(y[:, 0] == 0, 0., y[:, 4])
    metrics['joint'] = dict(n=int(idx.sum()), brier=brier(joint[idx], actual[idx]))
    return metrics


@torch.no_grad()
def evaluate(model, data, device):
    val = checked_split(data)
    t = tensor_data(data, device)
    val_ids = np.flatnonzero(val)
    order = val_ids[np.lexsort((data['step'][val_ids], data['traj_id'][val_ids]))]
    steps = int(data['step'].max()) + 1
    grid = order.reshape(-1, steps)
    if (not np.all(data['step'][grid] == np.arange(steps))
            or not np.all(data['traj_id'][grid] == data['traj_id'][grid[:, :1]])):
        raise ValueError('Expected complete held-out trajectories')
    tr = torch.as_tensor(~val, device=device)
    dy = t['x_next'] - t['x_t']
    # Time- and action-conditional mean displacement, fit only on training rows.
    means = torch.zeros((steps, HOLD + 1, dy.shape[-1]), device=device)
    for s in range(steps):
        for a in range(HOLD):
            ids = tr & (torch.as_tensor(data['step'], device=device) == s) & (t['option'] == a)
            if ids.any():
                means[s, a] = dy[ids].mean(0)
    ids = torch.as_tensor(order, device=device)
    d, terminal, immediate = model(*(t[k][ids] for k in TENSOR_FIELDS[:5]))
    pred = d.mean(0)
    mv = dy[ids].norm(dim=-1) > 1e-8
    one = dict(n=len(ids), n_moving=int(mv.sum()), rmse=rmse(pred, dy[ids]),
               persistence_rmse=rmse(torch.zeros_like(pred), dy[ids]),
               mean_displacement_rmse=rmse(means[data['step'][order], t['option'][ids]], dy[ids]),
               moving_cosine=float(F.cosine_similarity(pred[mv], dy[ids][mv]).mean()) if mv.any() else None,
               delta_std_mean=float(d.std(0, unbiased=False).mean()))
    open_loop = {}
    first = torch.as_tensor(grid[:, 0], device=device)
    start = t['x_t'][first]
    state = [start] * len(model.members)
    baseline = start.clone()
    for s, col in enumerate(grid.T):
        ii = torch.as_tensor(col, device=device)
        args = tuple(t[k][ii] for k in TENSOR_FIELDS[1:5])
        for m in range(len(state)):
            state[m] = state[m] + model.member(m, state[m], *args)[0]
        baseline += means[s, t['option'][ii]]
        if s + 1 in (2, 4, steps):
            actual = t['x_next'][ii]
            open_loop[str(s + 1)] = dict(n=len(ii), wm=rmse(torch.stack(state).mean(0), actual),
                                         persistence=rmse(start, actual), mean_displacement=rmse(baseline, actual))
    end, mid = model.properties(terminal).mean(0), model.properties(immediate).mean(0)
    # Rank terminal branches from their initial transitions, paired within the same retrieval start.
    p = (end[::steps, 0] * end[::steps, 4]).cpu().numpy()
    y = data['terminal'][grid[:, 0]]
    reward = np.where(y[:, 0] == 0, 0., y[:, 4])
    groups = data['start_id'][grid[:, 0]]
    good = 0.
    n = 0
    for group in np.unique(groups):
        idx = np.flatnonzero((groups == group) & np.isfinite(reward))
        i, j = np.triu_indices(len(idx), 1)
        a, b = idx[i], idx[j]
        true, est = reward[a] - reward[b], p[a] - p[b]
        use = true != 0
        good += np.count_nonzero(true[use] * est[use] > 0) + .5 * np.count_nonzero(est[use] == 0)
        n += int(use.sum())
    final_rows = torch.arange(steps - 1, len(ids), steps, device=device)
    return dict(single_step=one, open_loop=open_loop,
                terminal=outcome_metrics(end[final_rows], t['terminal'][ids][final_rows],
                                         t['terminal_mask'][ids][final_rows]),
                immediate=outcome_metrics(mid, t['immediate'][ids], t['immediate_mask'][ids]),
                heldout_branch_ranking=dict(n_pairs=n, accuracy=good / n if n else None),
                n_train_pockets=len(np.unique(data['pocket_id'][~val])),
                n_val_pockets=len(np.unique(data['pocket_id'][val])))


def synthetic_dataset(seed=0):
    """State/action/time-dependent dynamics and independent toy outcome oracle."""
    rng = np.random.default_rng(seed)
    nt, steps, width, fpdim = 24, 6, 8, 12
    kin = rng.normal(0, .4, (nt, width)).astype(np.float32)
    fp = rng.normal(0, 1, (4, fpdim)).astype(np.float32)
    pocket = np.repeat(np.arange(4), nt // 4)
    opt = rng.integers(0, HOLD + 1, (nt, steps))
    states = [kin]
    for i in range(steps):
        delta = .08 * np.tanh(states[-1] + .1 * opt[:, i, None] + i / steps)
        states.append(np.where(opt[:, i, None] == HOLD, states[-1], states[-1] + delta))
    s = np.stack(states, 1).astype(np.float32)
    qed = (.8 - .1 * np.linalg.norm(s[:, 1:] - s[:, :1], axis=-1)).astype(np.float32)
    valid = (qed > .75).astype(np.float32)
    lab = np.stack((valid, np.where(valid, qed, np.nan), np.where(valid, 3., np.nan),
                    np.where(valid, 23., np.nan), np.where(valid, qed >= .75, np.nan)), -1).astype(np.float32)
    rep = lambda x: np.repeat(x, steps, 0)
    flatten = lambda x: x.reshape(-1, x.shape[-1])
    final = rep(lab[:, -1])
    immediate = flatten(lab)
    immediate_mask = np.isfinite(immediate)
    immediate_mask[1::3] = False
    return dict(x_t=flatten(s[:, :-1]), x_next=flatten(s[:, 1:]), x0=rep(kin), fp=rep(fp[pocket]),
                option=opt.ravel(), step=np.tile(np.arange(steps), nt), traj_id=rep(np.arange(nt)),
                t=np.tile(np.arange(steps, dtype=np.float32) / steps, nt), pocket_id=rep(pocket),
                val=rep(pocket == 3), start_id=rep(np.arange(nt) // 3), terminal=final,
                terminal_mask=np.isfinite(final), immediate=immediate, immediate_mask=immediate_mask,
                feature_mean=np.zeros(fpdim, np.float32), feature_std=np.ones(fpdim, np.float32),
                refiner_signature=np.asarray('synthetic'), qed_threshold=.75)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/wm.yaml')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--tag', default='', help='Checkpoint/results suffix, e.g. _rank')
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    seed = cfg['seed']
    seed_all(seed, cpu_threads=cfg.get('cpu_threads'))
    device = torch.device('cpu') if args.smoke else choose_device(cfg)
    out = Path(cfg['paths']['results'])
    data = synthetic_dataset(seed) if args.smoke else load_dataset(out / 'wm_rollout' / 'dataset.npz')
    arch = dict(members=2, width=32, fp_hidden=8) if args.smoke else cfg['world_model']
    train = dict(epochs=1, batch_size=32, lr=.001) if args.smoke else cfg['wm_train']
    model, losses = fit(data, arch, train, device, seed)
    summary = evaluate(model, data, device)
    summary['train_loss'] = losses
    if not args.smoke:
        model.save(Path(cfg['paths']['checkpoints']) / f'wm_ensemble{args.tag}.pt', seed=seed, training=train,
                   steps=int(data['step'].max()) + 1, refiner_signature=str(data['refiner_signature']))
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / f'wm_training{args.tag}.json', summary)
    print(summary)


if __name__ == '__main__':
    main()

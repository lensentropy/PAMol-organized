"""Evaluate branch-set-constrained policies from a trained outcome head.

Compares top-1 and thresholded gates over: all branches, HOLD + first-move only,
HOLD + fixed only.  Reports per-pocket bootstrap CIs on the realized gain.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .traj_outcome import OutcomeHead, forward_starts, load_npz, split_indices, tensors

SETS = {
    'all': list(range(10)),
    'first': [0, 1, 2, 3, 4],
    'fixed': [0, 5, 6, 7, 8],
    'first_only': [1, 2, 3, 4],
    'fixed_only': [5, 6, 7, 8],
}


@torch.no_grad()
def predict(model, data, idx, x_mean, x_scale, mode):
    x0, fp, actions, joint, valid, qed = tensors(data, idx, x_mean, x_scale)
    pj = []
    for i in range(0, len(x0), 512):
        sl = slice(i, i + 512)
        out = forward_starts(model, x0[sl], fp[sl], actions[sl], mode)
        pj.append(torch.sigmoid(out[..., 0]))
    return torch.cat(pj).numpy(), joint.numpy()


def evaluate_set(p, y, ids, tau):
    ids = list(ids)
    hold = y[:, 0]
    top = np.asarray(ids)[p[:, ids].argmax(1)]
    got_top = y[np.arange(len(y)), top]
    moved = top != 0
    out = dict(oracle=float(y[:, ids].max(1).mean()),
               top1=float(got_top.mean()), top1_delta=float((got_top - hold).mean()),
               top1_moved=float(moved.mean()),
               top1_rescue=float(got_top[(hold == 0) & moved].mean()) if ((hold == 0) & moved).any() else None,
               top1_harm=float(1 - got_top[(hold == 1) & moved].mean()) if ((hold == 1) & moved).any() else None)
    non = [i for i in ids if i != 0]
    if non:
        move = p[:, 0] < tau
        best = np.asarray(non)[p[:, non].argmax(1)]
        act = np.where(move, best, 0)
        got = y[np.arange(len(y)), act]
        out.update(gate=float(got.mean()), gate_delta=float((got - hold).mean()),
                   gate_coverage=float(move.mean()),
                   gate_rescue=float(got[(hold == 0) & move].mean()) if ((hold == 0) & move).any() else None,
                   gate_harm=float(1 - got[(hold == 1) & move].mean()) if ((hold == 1) & move).any() else None)
    return out


def boot_ci(p, y, ids, kind, tau, pockets, n_boot=10000, seed=0):
    ids = list(ids)
    hold = y[:, 0]
    if kind == 'top1':
        act = np.asarray(ids)[p[:, ids].argmax(1)]
    else:
        non = [i for i in ids if i != 0]
        best = np.asarray(non)[p[:, non].argmax(1)]
        act = np.where(p[:, 0] < tau, best, 0)
    delta = y[np.arange(len(y)), act] - hold
    vals = []
    for pk in np.unique(pockets):
        vals.append(delta[pockets == pk].mean())
    vals = np.asarray(vals)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def margin_policy(p, y, margin):
    first = [1, 2, 3, 4]
    fixed = [5, 6, 7, 8]
    pf = p[:, first].max(1)
    px = p[:, fixed].max(1)
    ph = p[:, 0]
    bf = np.asarray(first)[p[:, first].argmax(1)]
    bx = np.asarray(fixed)[p[:, fixed].argmax(1)]
    choose_fixed = (px > pf + margin) & (px > ph + margin)
    choose_first = (~choose_fixed) & (pf > ph)
    act = np.where(choose_fixed, bx, np.where(choose_first, bf, 0))
    got = y[np.arange(len(y)), act]
    hold = y[:, 0]
    moved = act != 0
    fixed_moved = choose_fixed
    return dict(margin=float(margin), joint=float(got.mean()), delta=float((got - hold).mean()),
                moved=float(moved.mean()), fixed_frac=float(fixed_moved.mean()),
                rescue=float(got[(hold == 0) & moved].mean()) if ((hold == 0) & moved).any() else None,
                harm=float(1 - got[(hold == 1) & moved].mean()) if ((hold == 1) & moved).any() else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--val-data', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--test-data', required=True)
    ap.add_argument('--mode', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    ck = torch.load(args.model, map_location='cpu', weights_only=False)
    model = OutcomeHead(use_fp=ck['use_fp'], use_actions=ck['use_actions'])
    model.load_state_dict(ck['model'])
    model.eval()
    x_mean, x_scale = np.asarray(ck['x_mean']), np.asarray(ck['x_scale'])
    val = load_npz(args.val_data)
    spec = json.loads(Path(args.split).read_text(encoding='utf-8'))
    pv, yv = predict(model, val, split_indices(val, spec['val_keys']), x_mean, x_scale, args.mode)
    test = load_npz(args.test_data)
    pt, yt = predict(model, test, np.arange(len(test['x0'])), x_mean, x_scale, args.mode)
    pockets = np.asarray(test['pocket_key']).astype(str)[test['pocket_id']]
    result = {'mode': args.mode, 'val': {}, 'test': {}, 'margin': {}}
    best_margin = None
    for margin in (0.0, 0.02, 0.05, 0.1, 0.2):
        vm = margin_policy(pv, yv, margin)
        if best_margin is None or vm['delta'] > best_margin[0]:
            best_margin = (vm['delta'], margin, vm)
    margin = best_margin[1]
    tm = margin_policy(pt, yt, margin)
    result['margin'] = dict(margin=margin, val=best_margin[2], test=tm)
    print(f'margin {margin:.2f}: test joint {tm["joint"]:.3f} delta {tm["delta"]:+.3f} '
          f'moved {tm["moved"]:.3f} fixed {tm["fixed_frac"]:.3f} '
          f'rescue {tm["rescue"]:.3f} harm {tm["harm"]:.3f}')
    print(f'{"set":10s} {"oracle":>7s} {"top1":>7s} {"top1d":>7s} {"top1CI":>17s} '
          f'{"tau":>5s} {"gate":>7s} {"gated":>7s} {"cov":>5s} {"rescue":>6s} {"harm":>5s}')
    for name, ids in SETS.items():
        # choose gate tau on val
        best = None
        for tau in np.arange(0.1, 0.95, 0.05):
            g = evaluate_set(pv, yv, ids, float(tau))
            if 'gate_delta' not in g:
                continue
            if g['gate_coverage'] > 0.35:
                continue
            if best is None or g['gate_delta'] > best[0]:
                best = (g['gate_delta'], float(tau), g)
        if best is None:
            best = (0.0, 0.6, evaluate_set(pv, yv, ids, 0.6))
        tau = best[1]
        vt = evaluate_set(pv, yv, ids, tau)
        tt = evaluate_set(pt, yt, ids, tau)
        tci = boot_ci(pt, yt, ids, 'top1', tau, pockets)
        gci = boot_ci(pt, yt, ids, 'gate', tau, pockets) if 'gate_delta' in tt else None
        result['val'][name] = dict(tau=tau, **vt)
        result['test'][name] = dict(tau=tau, **tt, top1_ci=tci, gate_ci=gci)
        print(f'{name:10s} {tt["oracle"]:7.3f} {tt["top1"]:7.3f} {tt["top1_delta"]:+7.3f} '
              f'[{tci[0]:+.3f},{tci[1]:+.3f}] {tau:5.2f} '
              f'{tt.get("gate", float("nan")):7.3f} {tt.get("gate_delta", float("nan")):+7.3f} '
              f'{tt.get("gate_coverage", float("nan")):5.3f} '
              f'{(tt.get("gate_rescue") or float("nan")):6.3f} {(tt.get("gate_harm") or float("nan")):5.3f}')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', args.out)


if __name__ == '__main__':
    main()

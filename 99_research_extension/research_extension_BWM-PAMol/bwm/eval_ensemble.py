"""Ensemble evaluation for trajectory-outcome heads (average P(J) across seeds)."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .eval_policy import SETS, boot_ci, evaluate_set, margin_policy
from .traj_outcome import OutcomeHead, forward_starts, load_npz, pair_accuracy, split_indices, tensors


@torch.no_grad()
def predict(model, data, idx, x_mean, x_scale, mode):
    x0, fp, actions, joint, valid, qed = tensors(data, idx, x_mean, x_scale)
    out = []
    for i in range(0, len(x0), 512):
        sl = slice(i, i + 512)
        out.append(torch.sigmoid(forward_starts(model, x0[sl], fp[sl], actions[sl], mode)[..., 0]))
    return torch.cat(out).numpy(), joint.numpy()


def load_model(path, mode):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = OutcomeHead(use_fp=ck['use_fp'], use_actions=ck['use_actions'])
    model.load_state_dict(ck['model'])
    model.eval()
    return model, np.asarray(ck['x_mean']), np.asarray(ck['x_scale'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', action='append', required=True)
    ap.add_argument('--val-data', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--test-data', required=True)
    ap.add_argument('--mode', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    val = load_npz(args.val_data)
    spec = json.loads(Path(args.split).read_text(encoding='utf-8'))
    vi = split_indices(val, spec['val_keys'])
    test = load_npz(args.test_data)
    ti = np.arange(len(test['x0']))
    pvs, pts, yv, yt = [], [], None, None
    for path in args.model:
        model, mu, sd = load_model(path, args.mode)
        p, y = predict(model, val, vi, mu, sd, args.mode)
        pvs.append(p)
        yv = y
        p, y = predict(model, test, ti, mu, sd, args.mode)
        pts.append(p)
        yt = y
    pv = np.mean(pvs, 0)
    pt = np.mean(pts, 0)
    pockets = np.asarray(test['pocket_key']).astype(str)[test['pocket_id']]

    hold = yt[:, 0]
    auc = float(roc_auc_score((hold == 0), 1 - pt[:, 0])) if hold.min() < hold.max() else None
    pair, pair_group, pair_all = pair_accuracy(torch.as_tensor(pt), torch.as_tensor(yt))
    print(f'ensemble n={len(args.model)} auc {auc:.3f} pair {pair:.3f} (all {pair_all:.3f})')

    result = {'mode': args.mode, 'n_models': len(args.model), 'auc': auc, 'pair': pair,
              'pair_all': pair_all, 'val': {}, 'test': {}, 'margin': {}}
    best_margin = None
    for margin in (0.0, 0.02, 0.05, 0.1, 0.2):
        vm = margin_policy(pv, yv, margin)
        if best_margin is None or vm['delta'] > best_margin[0]:
            best_margin = (vm['delta'], margin, vm)
    margin = best_margin[1]
    tm = margin_policy(pt, yt, margin)
    result['margin'] = dict(margin=margin, val=best_margin[2], test=tm)
    print(f'margin {margin:.2f}: joint {tm["joint"]:.3f} delta {tm["delta"]:+.3f} '
          f'moved {tm["moved"]:.3f} fixed {tm["fixed_frac"]:.3f} '
          f'rescue {tm["rescue"]:.3f} harm {tm["harm"]:.3f}')

    print(f'{"set":8s} {"oracle":>7s} {"top1":>7s} {"top1d":>7s} {"top1CI":>17s} '
          f'{"tau":>5s} {"gate":>7s} {"gated":>7s} {"cov":>5s}')
    for name, ids in SETS.items():
        best = None
        for tau in np.arange(0.1, 0.95, 0.05):
            g = evaluate_set(pv, yv, ids, float(tau))
            if 'gate_delta' not in g or g['gate_coverage'] > 0.35:
                continue
            if best is None or g['gate_delta'] > best[0]:
                best = (g['gate_delta'], float(tau), g)
        if best is None:
            best = (0.0, 0.6, evaluate_set(pv, yv, ids, 0.6))
        tau = best[1]
        vt = evaluate_set(pv, yv, ids, tau)
        tt = evaluate_set(pt, yt, ids, tau)
        tci = boot_ci(pt, yt, ids, 'top1', tau, pockets)
        result['val'][name] = dict(tau=tau, **vt)
        result['test'][name] = dict(tau=tau, **tt, top1_ci=tci)
        print(f'{name:8s} {tt["oracle"]:7.3f} {tt["top1"]:7.3f} {tt["top1_delta"]:+7.3f} '
              f'[{tci[0]:+.3f},{tci[1]:+.3f}] {tau:5.2f} '
              f'{tt.get("gate", float("nan")):7.3f} {tt.get("gate_delta", float("nan")):+7.3f} '
              f'{tt.get("gate_coverage", float("nan")):5.3f}')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', args.out)


if __name__ == '__main__':
    main()

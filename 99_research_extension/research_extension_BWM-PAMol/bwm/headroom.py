"""Planning headroom from decoded locked-pocket branches.

For every start, six branch outcomes are available: four committed options, HOLD,
and one random sequence.  The oracle picks the best decoded branch; the gap to HOLD
is the maximum a perfect planner could win on these branches.  All numbers are
molecular (valid & QED >= threshold), never latent-space proxies.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BRANCHES = ('fix0', 'fix1', 'fix2', 'fix3', 'hold', 'random')
EDITED = (0, 1, 2, 3, 5)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_run(path):
    p = Path(path)
    if p.is_dir():
        p = p / 'outcomes.npz'
    if not p.is_file():
        raise FileNotFoundError(p)
    with np.load(p, allow_pickle=False) as src:
        run = {k: src[k] for k in src.files}
    for key in ('pocket_id', 'pocket_key', 'branch', 'valid', 'qed', 'joint', 'disp', 'norm0', 'norm1'):
        if key not in run:
            raise KeyError(f'{p}: missing {key}')
    joint = run['joint']
    if joint.ndim != 2 or joint.shape[1] != len(BRANCHES):
        raise ValueError(f'{p}: joint must be (n_starts, {len(BRANCHES)})')
    run['_path'] = str(p)
    run['_sha256'] = sha256(p)
    return run


def _pocket_means(run, per_start):
    keys = np.asarray(run['pocket_key']).astype(str)
    pid = np.asarray(run['pocket_id'], dtype=np.int64)
    out = {}
    for i, k in enumerate(keys):
        mask = pid == i
        if not mask.any():
            continue
        out[str(k)] = {name: float(np.asarray(v)[mask].mean()) for name, v in per_start.items()}
        out[str(k)]['n_starts'] = int(mask.sum())
    return out


def _bootstrap(values, n_boot, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(1)
    return float(values.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _mde80(p, n, pockets):
    se = np.sqrt(max(2 * p * (1 - p), 1e-12) / max(n * pockets, 1))
    return float((1.96 + 0.84) * se)


def summarize(run, n_boot=10000, seed=0):
    joint = run['joint'].astype(np.float64)
    valid = run['valid'].astype(np.float64)
    qed = run['qed'].astype(np.float64)
    disp = run['disp'].astype(np.float64)
    n, b = joint.shape
    hold = joint[:, 4]
    oracle = joint.max(1)
    oracle_fixed = joint[:, :4].max(1)
    oracle_fixed_hold = joint[:, :5].max(1)
    nonhold = joint[:, EDITED[:4] + (5,)].max(1)
    gain = oracle - hold
    gain_fixed = oracle_fixed - hold
    gain_fixed_hold = oracle_fixed_hold - hold
    hold_best = hold >= oracle
    hold_best_fixed = hold >= oracle_fixed_hold
    p_fail = hold == 0
    rescue = float(nonhold[p_fail].mean()) if p_fail.any() else None
    rescue_fixed = float(oracle_fixed[p_fail].mean()) if p_fail.any() else None
    branch_std = joint.std(1)
    distinct = np.asarray([len(np.unique(row)) for row in joint], dtype=np.float64)

    per_start = dict(hold=hold, oracle=oracle, oracle_fixed=oracle_fixed,
                     oracle_fixed_hold=oracle_fixed_hold, nonhold=nonhold, gain=gain,
                     gain_fixed=gain_fixed, gain_fixed_hold=gain_fixed_hold,
                     hold_best=hold_best.astype(float), hold_best_fixed=hold_best_fixed.astype(float),
                     p_fail=p_fail.astype(float), branch_std=branch_std, distinct=distinct)
    pm = _pocket_means(run, per_start)
    keys = sorted(pm)
    hold_p = np.asarray([pm[k]['hold'] for k in keys])
    oracle_p = np.asarray([pm[k]['oracle'] for k in keys])
    gain_p = np.asarray([pm[k]['gain'] for k in keys])
    oracle_fixed_hold_p = np.asarray([pm[k]['oracle_fixed_hold'] for k in keys])
    gain_fixed_hold_p = np.asarray([pm[k]['gain_fixed_hold'] for k in keys])
    hold_mean, hold_ci = _bootstrap(hold_p, n_boot, seed)
    oracle_mean, oracle_ci = _bootstrap(oracle_p, n_boot, seed)
    gain_mean, gain_ci = _bootstrap(gain_p, n_boot, seed)
    oracle_fixed_hold_mean, oracle_fixed_hold_ci = _bootstrap(oracle_fixed_hold_p, n_boot, seed + 3)
    gain_fixed_hold_mean, gain_fixed_hold_ci = _bootstrap(gain_fixed_hold_p, n_boot, seed + 4)

    per_branch = {}
    key_to_id = {str(k): i for i, k in enumerate(np.asarray(run['pocket_key']).astype(str))}
    for i, name in enumerate(BRANCHES):
        vals = np.asarray([float(joint[run['pocket_id'] == key_to_id[k], i].mean()) for k in keys])
        mean, ci = _bootstrap(vals, n_boot, seed + 1 + i)
        per_branch[name] = dict(joint_mean=mean, joint_ci=ci,
                                joint_mean_start=float(joint[:, i].mean()),
                                valid_mean_start=float(valid[:, i].mean()),
                                disp_mean_start=float(disp[:, i].mean()))

    edit_disp = disp[:, EDITED].reshape(-1)
    edit_joint = joint[:, EDITED].reshape(-1)
    edit_valid = valid[:, EDITED].reshape(-1)
    cut = np.quantile(edit_disp, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(edit_disp, cut)
    disp_bins = []
    for q in range(5):
        m = bins == q
        if not m.any():
            continue
        disp_bins.append(dict(bin=q + 1, n=int(m.sum()), disp_mean=float(edit_disp[m].mean()),
                              valid=float(edit_valid[m].mean()), joint=float(edit_joint[m].mean())))
    norm_ratio = (run['norm1'] / np.maximum(run['norm0'][:, None], 1e-12))[:, EDITED].mean()

    p = float(hold.mean())
    summary = dict(
        path=run['_path'], sha256=run['_sha256'], n_starts=int(n), n_pockets=int(len(keys)),
        threshold=float(np.asarray(run['threshold'])) if 'threshold' in run else None,
        hold_joint=float(hold.mean()), hold_ci=hold_ci,
        oracle_joint=float(oracle.mean()), oracle_ci=oracle_ci,
        oracle_nonhold=float(nonhold.mean()), gain=float(gain.mean()), gain_ci=gain_ci,
        oracle_fixed_hold=float(oracle_fixed_hold.mean()),
        oracle_fixed_hold_ci=oracle_fixed_hold_ci,
        gain_fixed_hold=float(gain_fixed_hold.mean()),
        gain_fixed_hold_ci=gain_fixed_hold_ci,
        hold_best=float(hold_best.mean()), hold_best_fixed=float(hold_best_fixed.mean()),
        p_fail=float(p_fail.mean()), rescue=rescue, rescue_fixed=rescue_fixed,
        branch_std=float(branch_std.mean()), distinct=float(distinct.mean()),
        per_branch=per_branch, disp_bins=disp_bins, norm_ratio_edited=float(norm_ratio),
        pocket_means=pm,
        mde80_1000=dict(effect=_mde80(p, 1000, len(keys)), attempts=1000, pockets=len(keys)),
        mde80_64=dict(effect=_mde80(p, 64, len(keys)), attempts=64, pockets=len(keys)),
        oracle_gain_se=float(gain_p.std(ddof=1) / np.sqrt(len(keys))) if len(keys) > 1 else None,
        oracle_gain_mde80=float(2.8 * gain_p.std(ddof=1) / np.sqrt(len(keys))) if len(keys) > 1 else None,
    )
    return summary


def compare(a, b):
    ka, kb = set(a['pocket_means']), set(b['pocket_means'])
    if ka != kb:
        raise ValueError(f'run pocket sets differ: {len(ka)} vs {len(kb)}')
    keys = sorted(ka)
    out = {}
    for name in ('hold', 'oracle', 'oracle_fixed_hold', 'gain', 'gain_fixed_hold'):
        va = np.asarray([a['pocket_means'][k][name] for k in keys])
        vb = np.asarray([b['pocket_means'][k][name] for k in keys])
        diff = va - vb
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(diff), size=(10000, len(diff)))
        means = diff[idx].mean(1)
        out[name] = dict(mean=float(diff.mean()),
                         ci=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                         wins=int((diff > 0).sum()), losses=int((diff < 0).sum()), ties=int((diff == 0).sum()))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True,
                        help='name=path (path may be a run dir or outcomes.npz)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)

    runs = {}
    for spec in args.run:
        if '=' not in spec:
            raise ValueError(f'--run expects name=path, got {spec!r}')
        name, path = spec.split('=', 1)
        runs[name] = summarize(load_run(path), args.bootstrap, args.seed)

    print(f'{"run":10s} {"P":>3s} {"HOLD":>7s} {"oracle":>7s} {"gain":>7s} {"95% CI":>17s} '
          f'{"best":>6s} {"fail":>6s} {"rescue":>7s}')
    for name, s in runs.items():
        print(f'{name:10s} {s["n_pockets"]:3d} {s["hold_joint"]:7.4f} {s["oracle_joint"]:7.4f} '
              f'{s["gain"]:7.4f} [{s["gain_ci"][0]:7.4f},{s["gain_ci"][1]:7.4f}] '
              f'{s["hold_best"]:6.3f} {s["p_fail"]:6.3f} '
              f'{(s["rescue"] if s["rescue"] is not None else float("nan")):7.3f}')
        rf = s["rescue_fixed"]
        print(f'  fixed+HOLD oracle {s["oracle_fixed_hold"]:.4f} gain {s["gain_fixed_hold"]:+.4f} '
              f'[{s["gain_fixed_hold_ci"][0]:+.4f},{s["gain_fixed_hold_ci"][1]:+.4f}] '
              f'hold_best_fixed {s["hold_best_fixed"]:.3f} '
              f'rescue_fixed {(rf if rf is not None else float("nan")):.3f}')
        print('  ' + '  '.join(f'{k}={v["joint_mean"]:.3f}' for k, v in s['per_branch'].items()))

    names = list(runs)
    comparisons = {}
    if len(names) > 1:
        base = names[0]
        for other in names[1:]:
            comparisons[f'{other}_minus_{base}'] = compare(runs[other], runs[base])
            print(f'\n{other} - {base}:')
            for k, v in comparisons[f'{other}_minus_{base}'].items():
                print(f'  {k:6s} {v["mean"]:+.4f} [{v["ci"][0]:+.4f},{v["ci"][1]:+.4f}] '
                      f'w/l/t {v["wins"]}/{v["losses"]}/{v["ties"]}')

    payload = dict(runs=runs, comparisons=comparisons, bootstrap=args.bootstrap, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'\nwrote {args.out}')
    return payload


if __name__ == '__main__':
    main()

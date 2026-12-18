"""Render the four headline figures from the JSON/CSV artifacts (no raw data needed)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def phase1(results):
    rows = []
    for label, name, step in (('baseline', 'dev_scale005b', '0'),
                              ('scale .05', 'dev_scale005b', '4'),
                              ('scale .10', 'dev_scale010', '4'),
                              ('scale .15', 'dev_scale015', '4')):
        p = results / name / 'results.json'
        if not p.is_file():
            continue
        arm = json.load(open(p))['arms'][step]['aggregate']['molecular']
        rows.append(dict(label=label, validity=arm['validity'], qed=arm['qed'],
                         uniqueness=arm['uniqueness'], novelty=arm['novelty']))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', default='/root/autodl-tmp/BWM_PAMol/results')
    ap.add_argument('--out', default='/root/autodl-tmp/BWM_PAMol/results/figures')
    args = ap.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'figure.dpi': 160, 'font.size': 9, 'axes.grid': True,
                         'grid.alpha': .25, 'axes.spines.top': False, 'axes.spines.right': False})

    # 1. Phase 1 quality/diversity trade-off
    p = phase1(results)
    if len(p):
        x = np.arange(len(p))
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        w = .2
        for i, (col, color, label) in enumerate((('validity', '#4C72B0', 'validity'),
                                                 ('qed', '#55A868', 'QED'),
                                                 ('uniqueness', '#C44E52', 'uniqueness'),
                                                 ('novelty', '#8172B2', 'novelty'))):
            ax.bar(x + (i - 1.5) * w, p[col], w, label=label, color=color)
        ax.set_xticks(x, p['label'])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('value')
        ax.set_title('Phase 1: residual scale trade-off (dev, 4 Euler steps)')
        ax.legend(ncol=4, fontsize=7, loc='lower center')
        fig.tight_layout()
        fig.savefig(out / 'phase1_tradeoff.png')
        plt.close(fig)

    # 2. World-model open-loop error
    wm = json.load(open(results / 'wm_training.json')) if (results / 'wm_training.json').is_file() else None
    if wm:
        steps = sorted(int(k) for k in wm['open_loop'])
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        ax.plot(steps, [wm['open_loop'][str(s)]['wm'] for s in steps], 'o-', label='WM ensemble', color='#4C72B0')
        ax.plot(steps, [wm['open_loop'][str(s)]['persistence'] for s in steps], 's--', label='persistence', color='#C44E52')
        ax.plot(steps, [wm['open_loop'][str(s)]['mean_displacement'] for s in steps], '^:', label='mean displacement', color='#55A868')
        ax.set_xlabel('open-loop step')
        ax.set_ylabel('RMSE (PCA state)')
        ax.set_title('World model: multi-step rollout error')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / 'wm_open_loop.png')
        plt.close(fig)

    # 3. MPC arms
    mpc = results / 'wm_mpc' / 'summary.csv'
    if mpc.is_file():
        d = pd.read_csv(mpc)
        fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8))
        for ax, col, title in zip(axes, ('joint_quality_per_decode', 'validity', 'qed'),
                                  ('joint (valid & QED>=.75)', 'validity', 'QED')):
            ax.bar(d['arm'], d[col], color='#4C72B0')
            ax.set_title(title, fontsize=8)
            ax.tick_params(axis='x', rotation=35, labelsize=7)
        fig.suptitle('MPC arms (dev, 20 pockets x 32 attempts; 320 decodes/arm)', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / 'mpc_arms.png')
        plt.close(fig)

    # 4. Distillation arms
    dis = results / 'wm_distill' / 'dev' / 'summary.csv'
    if dis.is_file():
        d = pd.read_csv(dis)
        fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8))
        for ax, col, title in zip(axes, ('joint_quality_per_decode', 'validity', 'uniqueness'),
                                  ('joint (valid & QED>=.75)', 'validity', 'uniqueness')):
            ax.bar(d['arm'], d[col], color='#55A868')
            ax.set_title(title, fontsize=8)
            ax.tick_params(axis='x', rotation=30, labelsize=7)
        fig.suptitle('Distillation arms (dev; no WM/MPC at inference)', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / 'distill_arms.png')
        plt.close(fig)

    # 5. Binding arms (A8 Vina 1.1.2 fixed subset)
    bind = results / 'binding_test' / 'binding_summary.json'
    if bind.is_file():
        d = json.load(open(bind))['arms']
        names = list(d)
        short = {'A0_baseline': 'A0', 'A5_scale005': 'A5', 'A10_scale010': 'A10'}
        fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8))
        for ax, col, title in zip(axes, ('vina_mean', 'high_aff', 'high_aff_attempt'),
                                  ('Vina (lower better)', 'HighAff (docked)', 'HighAff / planned')):
            ax.bar([short.get(n, n) for n in names], [d[n][col] for n in names], color='#C44E52')
            ax.set_title(title, fontsize=8)
            ax.tick_params(axis='x', labelsize=8)
        fig.suptitle('Binding: official-47 fixed 12/pocket subset, Vina 1.1.2', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / 'binding_arms.png')
        plt.close(fig)

    # 6. MPC/student binding arms
    bind2 = results / 'binding_test_mpc' / 'binding_summary.json'
    if bind2.is_file():
        d = json.load(open(bind2))['arms']
        names = list(d)
        short = {'A_hold': 'A', 'C_greedy': 'C', 'D_ensemble': 'D', 'E_cvar': 'E', 'G_distilled': 'G'}
        fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8))
        for ax, col, title in zip(axes, ('vina_mean', 'high_aff', 'high_aff_attempt'),
                                  ('Vina (lower better)', 'HighAff (docked)', 'HighAff / planned')):
            ax.bar([short.get(n, n) for n in names], [d[n][col] for n in names], color='#4C72B0')
            ax.set_title(title, fontsize=8)
            ax.tick_params(axis='x', labelsize=8)
        fig.suptitle('MPC/student binding: official-47 fixed 12/pocket, Vina 1.1.2', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / 'binding_mpc_arms.png')
        plt.close(fig)

    print('wrote', sorted(str(p) for p in out.glob('*.png')))


if __name__ == '__main__':
    main()

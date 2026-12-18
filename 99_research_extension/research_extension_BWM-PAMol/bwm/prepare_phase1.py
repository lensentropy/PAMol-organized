"""Fit the train-only normalization, pair labels, and PCA; label dev without fitting."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .config import load_config, seed_all, write_json
from .data import DonorBank, OfficialData, PROP_NAMES, property_table, stats


def make_pairs(data, bank, groups, xprops, qed, clean, cfg):
    pairs, deltas = [], []
    counts = dict(rows=sum(map(len, groups.values())), not_clean=0, invalid_properties=0,
                  low_target_qed=0, qed_drop=0, no_donor=0, too_far=0,
                  accepted_targets=0, pairs=0)
    max_distance = float(cfg['max_distance'])
    min_target_qed = float(cfg.get('min_target_qed', 0.0))
    max_qed_drop = float(cfg.get('max_qed_drop', 1.0))
    max_per_target = 2 if cfg.get('second_donor', False) else 1
    reps = data.representatives('train', groups)
    for key, ids in groups.items():
        donors = (bank.retrieve(key, data.pocket['train'][reps[key]]) if key in reps
                  else np.empty(0, dtype=np.int64))
        for row in ids:
            if not clean[row]:
                counts['not_clean'] += 1
                continue
            if not np.isfinite(xprops[row]).all() or not np.isfinite(qed[row]):
                counts['invalid_properties'] += 1
                continue
            if qed[row] < min_target_qed:
                counts['low_target_qed'] += 1
                continue
            if not len(donors):
                counts['no_donor'] += 1
                continue
            delta = xprops[row] - xprops[donors]
            # Filter donors by the quality-preservation constraint first, then use
            # the closest remaining donor. Using the globally closest donor first
            # would reject a target whenever that one donor happens to have much
            # higher QED, even if a different eligible donor is a good match.
            allowed = np.flatnonzero(qed[donors] - qed[row] <= max_qed_drop)
            if not len(allowed):
                counts['qed_drop'] += 1
                continue
            distance = np.linalg.norm(delta[allowed], axis=1)
            order = np.argsort(distance, kind='stable')[:max_per_target]
            closest = allowed[order]
            selected = closest[distance[order] <= max_distance]
            if not len(selected):
                counts['too_far'] += 1
                continue
            counts['accepted_targets'] += 1
            for j in selected:
                pairs.append((row, donors[j]))
                deltas.append(delta[j])
    counts['pairs'] = len(pairs)
    counts['rejection_rate'] = 1 - counts['accepted_targets'] / counts['rows']
    eligible = (counts['accepted_targets'] + counts['no_donor'] + counts['too_far']
                + counts['qed_drop'] + counts['low_target_qed'])
    counts['matching_rejection_rate'] = 1 - counts['accepted_targets'] / eligible if eligible else None
    if not pairs:
        raise ValueError(f'No eligible labeled pairs: {counts}. Check data and retrieval/pair filters.')
    return np.asarray(pairs, dtype=np.int64), np.asarray(deltas, dtype=np.float32), counts


def nearest(x, centers, active):
    return active[np.argmin(((x[:, None, :] - centers[None, active, :]) ** 2).sum(-1), axis=1)]


def fit_options(x, k, min_count):
    if not 1 <= k <= 4 or len(x) < k or min_count < 1:
        raise ValueError('Options require 1–4 clusters, at least k pairs, and min_count >= 1')
    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10).fit(x)
    raw_labels = kmeans.labels_
    centers = kmeans.cluster_centers_.astype(np.float32)
    initial = np.bincount(raw_labels, minlength=k)
    counts = initial.copy()
    remap = np.arange(k)
    active = np.arange(k)
    # Merge the smallest undersized cluster into its nearest active neighbor;
    # update the surviving center as the mean of the combined members.
    merges = []
    while len(active) > 1 and counts[active].min() < min_count:
        src = int(active[np.argmin(counts[active])])
        active = active[active != src]
        if counts[src] == 0:
            candidates = active[counts[active] > 0]
        else:
            candidates = active
        dst = int(nearest(centers[src:src + 1], centers, candidates)[0])
        merges.append({'source': src, 'destination': dst, 'pairs': int(counts[src])})
        centers[dst] = ((centers[dst] * counts[dst] + centers[src] * counts[src])
                        / (counts[dst] + counts[src]))
        counts[dst] += counts[src]
        counts[src] = 0
        remap[remap == src] = dst
    return remap[raw_labels], centers, active, {
        'initial_counts': initial.tolist(), 'counts': counts.tolist(),
        'active': active.tolist(), 'merges': merges, 'mapping': remap.tolist(),
        'centers': centers.tolist(), 'hold_id': 4, 'delta_columns': PROP_NAMES,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args(argv)
    start = time.perf_counter()
    cfg = load_config(args.config)
    print(json.dumps(cfg, indent=2), flush=True)
    seed = int(cfg.get('seed', 0))
    seed_all(seed, use_torch=False)
    out = Path(cfg['paths']['prepared'])
    out.mkdir(parents=True, exist_ok=True)
    data = OfficialData(cfg, include_test=True)
    props = {s: property_table(data.rows[s], out / f'props_{s}.csv') for s in ('train', 'test')}
    bank = DonorBank(data, props['train'], cfg['retrieval'])
    raw_props = props['train'][PROP_NAMES].to_numpy(dtype=np.float32)
    train_props = raw_props[data.train_pairs]
    valid_props = np.isfinite(train_props).all(1)
    if not valid_props.any():
        raise ValueError('No valid training ligand properties')
    pmean, pstd = stats(train_props[valid_props])
    xprops = (raw_props - pmean) / pstd
    qed = pd.to_numeric(props['train']['qed'], errors='coerce').to_numpy(dtype=np.float64)
    reenc, clean = data.clean_latents()
    tr, tr_delta, tr_counts = make_pairs(data, bank, data.train_groups, xprops, qed, clean, cfg['pairs'])
    va, va_delta, va_counts = make_pairs(data, bank, data.dev_groups, xprops, qed, clean, cfg['pairs'])
    labels, centers, active, option_meta = fit_options(
        tr_delta, int(cfg['options']['k']), int(cfg['options']['min_count']))
    val_labels = nearest(va_delta, centers, active)
    option_meta['dev_counts'] = np.bincount(val_labels, minlength=len(centers)).tolist()
    print(json.dumps({'train': tr_counts, 'dev': va_counts, 'options': option_meta}), flush=True)

    clean_ids = data.train_pairs[clean[data.train_pairs]]
    clean_train = reenc[data.feat_row['train'][clean_ids]]
    k = int(cfg['pca']['k'])
    if not 0 < k <= min(clean_train.shape) or len(clean_train) < 2 or not np.isfinite(clean_train).all():
        raise ValueError(f'Invalid clean training latents for PCA(k={k}): {clean_train.shape}')
    pca = PCA(n_components=k, svd_solver='randomized', random_state=seed).fit(clean_train)
    np.savez(out / 'pca.npz', mean=pca.mean_.astype(np.float32),
             components=pca.components_.astype(np.float32),
             explained_variance=pca.explained_variance_.astype(np.float32))
    np.savez(out / 'norm.npz', pocket_mean=bank.mean, pocket_std=bank.std,
             prop_mean=pmean, prop_std=pstd)
    for split, pairs, opts in [('train', tr, labels), ('dev', va, val_labels)]:
        np.savez(out / f'pairs_{split}.npz', target_row=pairs[:, 0], donor_row=pairs[:, 1], option=opts)
    write_json(out / 'options.json', option_meta)
    meta = dict(train=tr_counts, dev=va_counts, pca_rows=len(clean_ids), pca_k=k,
                explained_fraction=float(pca.explained_variance_ratio_.sum()),
                n_donor_pockets=int((bank.donor_ids >= 0).sum()), config=cfg,
                pocket_norm='first usable official row per unique dev_split training pocket',
                seconds=time.perf_counter() - start)
    write_json(out / 'prepare_meta.json', meta)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""D5 latent statistics with one held-out reference distribution for all arms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def matrix(x, label):
    a = np.asarray(x).reshape(len(x), -1)
    if len(a) < 2 or a.shape[1] != 512 or not np.isfinite(a).all():
        raise ValueError(f"{label} must contain at least two finite 512-dimensional latents.")
    return a


def subset(x, n, seed):
    indices = np.random.default_rng(seed).choice(len(x), min(n, len(x)), replace=False)
    return x[indices]


def nearest(a, b):
    return np.concatenate([cdist(a[i : i + 1024], b).min(axis=1)
                           for i in range(0, len(a), 1024)])


def describe_distances(distances):
    return {key: float(value) for key, value in {
        "mean": np.mean(distances), "p50": np.quantile(distances, 0.5),
        "p95": np.quantile(distances, 0.95),
    }.items()}


def effective_rank(cov):
    eigenvalues = np.maximum(0, np.linalg.eigvalsh(cov))
    if not eigenvalues.any():
        return 0.0
    mass = eigenvalues[eigenvalues > 0] / eigenvalues.sum()
    return float(np.exp(-np.dot(mass, np.log(mass))))


def diagnose(gen, ref, mean, scale, seed, nn_sample):
    standardized_gen = (gen - mean) / scale
    standardized_ref = (ref - mean) / scale
    gen_cov = np.cov(standardized_gen, rowvar=False)
    ref_cov = np.cov(standardized_ref, rowvar=False)
    ref_mmd = subset(standardized_ref, 512, seed)
    gen_mmd = subset(standardized_gen, 512, seed + 1)
    dd = cdist(ref_mmd, ref_mmd, metric="sqeuclidean")
    bw = max(float(np.median(dd[np.triu_indices(len(dd), k=1)])), 1e-12)
    xx = np.exp(-cdist(gen_mmd, gen_mmd, metric="sqeuclidean") / bw)
    yy = np.exp(-dd / bw)
    xy = np.exp(-cdist(gen_mmd, ref_mmd, metric="sqeuclidean") / bw)

    ref_nn = subset(standardized_ref, nn_sample, seed)
    gen_nn = subset(standardized_gen, nn_sample, seed + 1)
    self_dist = cdist(ref_nn, ref_nn)
    np.fill_diagonal(self_dist, np.inf)
    threshold = float(np.quantile(self_dist.min(axis=1), 0.95))
    from_gen = nearest(standardized_gen, ref_nn)
    from_ref = nearest(standardized_ref, gen_nn)
    return {
        "gen_count": len(gen),
        "ref_count": len(ref),
        "gen_raw_l2_mean": float(np.linalg.norm(gen, axis=1).mean()),
        "ref_raw_l2_mean": float(np.linalg.norm(ref, axis=1).mean()),
        "mean_shift_l2_train_standardized": float(np.linalg.norm(
            standardized_gen.mean(axis=0) - standardized_ref.mean(axis=0))),
        "variance_shift_l2_train_standardized": float(np.linalg.norm(
            gen_cov.diagonal() - ref_cov.diagonal())),
        "covariance_shift_frobenius_train_standardized": float(np.linalg.norm(gen_cov - ref_cov)),
        "effective_rank": {"generated": effective_rank(gen_cov), "reference": effective_rank(ref_cov)},
        "mmd2_biased": float(xx.mean() + yy.mean() - 2 * xy.mean()),
        "mmd_bandwidth_reference_only": bw,
        "generated_to_reference_nn": describe_distances(from_gen),
        "reference_to_generated_nn": describe_distances(from_ref),
        "reference_leave_one_out_p95_radius": threshold,
        "reference_coverage_at_radius": float(np.mean(from_ref <= threshold)),
        "generated_support_at_radius": float(np.mean(from_gen <= threshold)),
        "nn_sample_counts": {"generated": len(gen_nn), "reference": len(ref_nn)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path,
                        help="Directory holding the fixed-split rows_v2.npz")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nn-sample", type=int, default=2048)
    args = parser.parse_args()
    if args.nn_sample < 2:
        parser.error("--nn-sample must be at least two")
    with np.load(args.data / "rows_v2.npz", allow_pickle=False) as rows:
        ref = matrix(rows["latent"][rows["is_dev"]], "fixed dev latents")
        center = rows["latent_mean"]
        scale = np.maximum(rows["latent_std"], 1e-8)
    gen = matrix(np.load(args.gen, mmap_mode="r"), "sampled latents")
    result = diagnose(gen, ref, center, scale, args.seed, args.nn_sample)
    result.update(seed=args.seed, reference_split="dev", generated_path=str(args.gen.resolve()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

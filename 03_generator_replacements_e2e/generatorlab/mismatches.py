"""Reproducible, one-to-one condition donors from distinct target groups."""
from __future__ import annotations

import numpy as np


def cross_group_permutation(groups, seed):
    """Keep the original condition distribution and pair only different groups."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) < 2:
        raise ValueError("A wrong-condition comparison requires at least two rows.")
    counts = np.unique(groups, return_counts=True)[1]
    largest = int(counts.max())
    if 2 * largest > len(groups):
        raise ValueError("A target group contains too many rows for a one-to-one mismatch.")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(groups))
    labels = rng.permutation(len(counts))
    unique = np.unique(groups)
    encoded = labels[np.searchsorted(unique, groups)]
    sorted_rows = shuffled[np.argsort(encoded[shuffled], kind="stable")]
    shift = int(rng.integers(largest, len(groups) - largest + 1))
    donors = np.empty_like(sorted_rows)
    donors[sorted_rows] = np.roll(sorted_rows, shift)
    if np.any(groups == groups[donors]):
        raise RuntimeError("Cross-group mismatch invariant failed.")
    return donors

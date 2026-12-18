from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from pmlab.data import RowData


class PairData:
    def __init__(self, root: str, cache="esm2_640"):
        self.rows = RowData(root)
        self.p = self.rows.pockets
        self.cache = self.p.caches[cache][0]
        self.train_idx = np.flatnonzero(~self.rows.is_dev)
        self.dev_idx = np.flatnonzero(self.rows.is_dev)
        self.group = self.rows.group
        self.smiles = [str(s) for s in self.rows.train_smiles]
        self._by_group = {}
        for i in self.train_idx:
            self._by_group.setdefault(int(self.group[i]), []).append(int(i))
        self._rng = np.random.default_rng(0)

    def sample_negative(self, i, rng, hard=False):
        gi = int(self.group[i])
        si = self.smiles[i]
        if hard:
            pool = [j for j in self._by_group.get(gi, []) if j != i and self.smiles[j] != si]
            if pool:
                return int(rng.choice(pool))
        for _ in range(100):
            j = int(rng.choice(self.train_idx))
            if int(self.group[j]) == gi or self.smiles[j] == si:
                continue
            return j
        return int(self.train_idx[0])

    def batch(self, idx, device="cuda", graph=False):
        idx = np.asarray(idx, dtype=np.int64)
        seq = torch.from_numpy(self.cache[idx]).to(device)
        mol = torch.from_numpy(self.rows.x_z[idx]).to(device)
        out = dict(seq=seq, mol=mol)
        if graph:
            b = self.p.graph_batch(idx, device)
            out["graph"] = (b["x"], b["g"], b["mask"])
        return out

    def fixed_eval(self, n_neg=1, n_hard=5, seed=0):
        rng = np.random.default_rng(seed)
        pos = [int(i) for i in self.dev_idx]
        neg = [[self.sample_negative(i, rng, False) for _ in range(n_neg)] for i in pos]
        hard = [[self.sample_negative(i, rng, True) for _ in range(n_hard)] for i in pos]
        return pos, neg, hard


class PairDataset(Dataset):
    def __init__(self, pairs: PairData, idx, hard_prob=0.3, seed=0):
        self.pairs = pairs
        self.idx = np.asarray(idx, dtype=np.int64)
        self.hard_prob = hard_prob
        self.seed = seed

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1000003 + int(self.idx[i]))
        j = self.pairs.sample_negative(int(self.idx[i]), rng, rng.random() < self.hard_prob)
        return int(self.idx[i]), int(j)


def collate_pairs(batch):
    return [b[0] for b in batch], [b[1] for b in batch]

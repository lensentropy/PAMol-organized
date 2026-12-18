"""Per-row data access for PAMol-ModuleLab.

Each official train row is a distinct ligand-bound pocket PDB.  We never collapse
to one representative per target_group for encoder/generator training; the group
index is kept only for split accounting and aggregation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {a: i + 4 for i, a in enumerate(AA)}
PAD, CLS, EOS, UNK = 0, 1, 2, 3
VOCAB = 24


def seq_to_ids(seq: str, max_len: int = 1024):
    ids = [CLS] + [AA_TO_ID.get(a, UNK) for a in seq.upper()] + [EOS]
    ids = ids[:max_len]
    return ids, [1] * len(ids)


class PocketData:
    def __init__(self, root: str | Path, graph_root: str | Path | None = None):
        self.root = Path(root)
        self.tr = np.load(self.root / "rows_v2.npz", allow_pickle=True)
        self.te = np.load(self.root / "test_rows_v2.npz", allow_pickle=True)
        root_bwm = Path.home() / "bwm-pamol/r3/fields_pfull/hgnn_graphs"
        self.graph_root_train = Path(graph_root) / "train" if graph_root else root_bwm / "train"
        self.graph_root_test = Path(graph_root) / "test" if graph_root else root_bwm / "test"
        self.graph_overrides = self.root / "graph_overrides" if (self.root / "graph_overrides").is_dir() else None
        self.fp = self.tr["fp"].astype(np.float32)
        self.ph = self.tr["ph"].astype(np.float32)
        self.ps = self.tr["ps"].astype(np.float32)
        self.fp_mean = self.tr["fp_mean"].astype(np.float32)
        self.fp_std = self.tr["fp_std"].astype(np.float32)
        self.fp_z = (self.fp - self.fp_mean) / self.fp_std
        self.fp_unit = (self.fp / np.maximum(np.linalg.norm(self.fp, axis=1, keepdims=True), 1e-9)
                        * np.sqrt(768)).astype(np.float32)
        self.test_fp = self.te["fp"].astype(np.float32)
        self.test_ph = self.te["ph"].astype(np.float32)
        self.test_ps = self.te["ps"].astype(np.float32)
        self.test_fp_z = (self.test_fp - self.fp_mean) / self.fp_std
        self.test_fp_unit = (self.test_fp / np.maximum(np.linalg.norm(self.test_fp, axis=1, keepdims=True), 1e-9)
                             * np.sqrt(768)).astype(np.float32)
        self.is_dev = self.tr["is_dev"].astype(bool)
        self.group = self.tr["group"].astype(np.int64)
        self.test_group = self.te["group"].astype(np.int64)
        self.graph_index = self.tr["graph_index"].astype(np.int64)
        self.test_graph_index = self.te["graph_index"].astype(np.int64)
        self.coords = self.tr["coords"].astype(np.float32)
        self.test_coords = self.te["coords"].astype(np.float32)
        self.lens = self.tr["lens"].astype(np.int64)
        self.test_lens = self.te["lens"].astype(np.int64)
        self.train_seq = [str(s) for s in self.tr["seq"]]
        self.test_seq = [str(s) for s in self.te["seq"]]
        self.train_keys = [str(k) for k in self.tr["key"]]
        self.test_keys = [str(k) for k in self.te["key"]]
        self.test_rows = self.te
        self.rows = self.tr
        self.caches = {}
        for name, tr_name, te_name in [
            ("esm2_640", "esm2_640_train.npy", "esm2_640_test.npy"),
            ("prott5_1024", "prott5_1024_train.npy", "prott5_1024_test.npy"),
        ]:
            if (self.root / tr_name).is_file():
                self.caches[name] = (np.load(self.root / tr_name).astype(np.float32),
                                     np.load(self.root / te_name).astype(np.float32))

    def _load_graph(self, fi, split):
        filename = f"{fi:06d}.npz"
        path = (self.graph_root_train if split == "train" else self.graph_root_test) / filename
        if self.graph_overrides is not None:
            override = self.graph_overrides / split / filename
            if override.is_file():
                path = override
        with np.load(path) as graph:
            return graph["x"].astype(np.float32), graph["g"].astype(np.float32)

    def graph_batch(self, idx, device="cuda"):
        idx = np.asarray(idx, dtype=np.int64)
        xs, gs, cs, ms = [], [], [], []
        for i in idx:
            x, g = self._load_graph(int(self.graph_index[i]), "train")
            n = len(x)
            xs.append(torch.from_numpy(x))
            gs.append(torch.from_numpy(g))
            cs.append(torch.from_numpy(self.coords[i, :n]))
            m = torch.zeros(n, dtype=torch.bool); m[:n] = True
            ms.append(m)
        n = max(x.size(0) for x in xs)
        X = torch.zeros(len(idx), n, 34)
        G = torch.zeros(len(idx), n, n)
        C = torch.zeros(len(idx), n, 3)
        M = torch.zeros(len(idx), n, dtype=torch.bool)
        for j, (x, g, c, m) in enumerate(zip(xs, gs, cs, ms)):
            k = x.size(0); X[j, :k] = x; G[j, :k, :k] = g; C[j, :k] = c; M[j, :k] = True
        return dict(x=X.to(device), g=G.to(device), mask=M.to(device), coords=C.to(device),
                    ph=torch.from_numpy(self.ph[idx]).to(device),
                    ps=torch.from_numpy(self.ps[idx]).to(device),
                    fp=torch.from_numpy(self.fp_unit[idx]).to(device))

    def test_graph_batch(self, device="cuda"):
        idx = np.arange(len(self.test_fp))
        xs, gs, cs = [], [], []
        for i in idx:
            x, g = self._load_graph(int(self.test_graph_index[i]), "test")
            xs.append(torch.from_numpy(x)); gs.append(torch.from_numpy(g))
            cs.append(torch.from_numpy(self.test_coords[i, :len(x)]))
        n = max(x.size(0) for x in xs)
        X = torch.zeros(len(idx), n, 34); G = torch.zeros(len(idx), n, n); C = torch.zeros(len(idx), n, 3)
        M = torch.zeros(len(idx), n, dtype=torch.bool)
        for j, (x, g, c) in enumerate(zip(xs, gs, cs)):
            k = x.size(0); X[j, :k] = x; G[j, :k, :k] = g; C[j, :k] = c; M[j, :k] = True
        return dict(x=X.to(device), g=G.to(device), mask=M.to(device), coords=C.to(device),
                    ph=torch.from_numpy(self.test_ph).to(device),
                    ps=torch.from_numpy(self.test_ps).to(device),
                    fp=torch.from_numpy(self.test_fp_unit).to(device))


class RowData:
    """Official-row latents and per-row F_p conditions for generator training."""

    def __init__(self, root: str | Path, cond_source: str = "e0"):
        root = Path(root)
        self.pockets = PocketData(root)
        self.cond_source = cond_source
        self.tr = self.pockets.tr
        self.x = self.tr["latent"].astype(np.float32)
        self.x_mean = self.tr["latent_mean"].astype(np.float32)
        self.x_std = self.tr["latent_std"].astype(np.float32)
        self.x_z = (self.x - self.x_mean) / self.x_std
        if cond_source == "e0":
            self.cond = self.pockets.fp_unit.astype(np.float32)
        else:
            self.cond = np.load((root / "encoder_fp" if (root / "encoder_fp").is_dir() else root.parent / "encoder_fp") / f"{cond_source}_train.npy").astype(np.float32)
            assert self.cond.shape == (len(self.x), 768)
        self.is_dev = self.pockets.is_dev
        self.group = self.pockets.group
        self.test_x = self.pockets.te["latent"].astype(np.float32)
        if cond_source == "e0":
            self.test_cond = self.pockets.test_fp_unit.astype(np.float32)
        else:
            self.test_cond = np.load((root / "encoder_fp" if (root / "encoder_fp").is_dir() else root.parent / "encoder_fp") / f"{cond_source}_test.npy").astype(np.float32)
            assert self.test_cond.shape == (len(self.test_x), 768)
        self.test_group = self.pockets.test_group
        self.train_smiles = [str(s) for s in self.tr["smiles"]]
        self.test_smiles = [str(s) for s in self.pockets.te["smiles"]]

    def stats(self):
        return dict(x_mean=self.x_mean, x_std=self.x_std,
                    fp_mean=self.pockets.fp_mean, fp_std=self.pockets.fp_std)


class RowDataset(Dataset):
    def __init__(self, rows: RowData, indices):
        self.rows = rows
        self.idx = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return {"x": torch.from_numpy(self.rows.x_z[j]), "cond": torch.from_numpy(self.rows.cond[j]),
                "row": torch.tensor(j, dtype=torch.long)}


def collate_rows(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}



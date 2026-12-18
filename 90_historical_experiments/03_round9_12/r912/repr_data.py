"""SMILES/SELFIES datasets and vocabularies for representation autoencoders."""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SMILES_RE = re.compile(r"Br|Cl|\[[^\]]+\]|.", re.S)


def canon(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m is not None else None


class Vocab:
    def __init__(self, tokens, kind="char"):
        self.kind = kind
        self.itos = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(set(tokens))
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad, self.bos, self.eos, self.unk = PAD, BOS, EOS, UNK

    def encode(self, s, max_len=128):
        toks = SMILES_RE.findall(s) if self.kind == "char" else s.split()
        ids = [self.bos] + [self.stoi.get(t, self.unk) for t in toks[:max_len - 2]] + [self.eos]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eos: break
            if i in (self.pad, self.bos): continue
            if 0 <= i < len(self.itos): out.append(self.itos[i])
        return "".join(out) if self.kind == "char" else "".join(out)


class SmilesRows:
    def __init__(self, data_root, kind="char", max_len=128):
        root = Path(data_root)
        tr = np.load(root / "rows_v2.npz", allow_pickle=True)
        te = np.load(root / "test_rows_v2.npz", allow_pickle=True)
        self.max_len = max_len
        self.kind = kind
        self.smiles_tr = [canon(s) for s in tr["smiles"]]
        self.smiles_te = [canon(s) for s in te["smiles"]]
        self.orig_tr = list(self.smiles_tr); self.orig_te = list(self.smiles_te)
        self.is_dev = tr["is_dev"].astype(bool)
        self.group = tr["group"].astype(int)
        self.valid_tr = np.array([s is not None and len(s) <= max_len * 2 for s in self.smiles_tr])
        self.valid_te = np.array([s is not None and len(s) <= max_len * 2 for s in self.smiles_te])
        if kind == "selfies":
            import selfies
            self.smiles_tr = [selfies.encoder(s) if s else None for s in self.smiles_tr]
            self.smiles_te = [selfies.encoder(s) if s else None for s in self.smiles_te]
        train_tokens = []
        for s, ok in zip(self.smiles_tr, self.valid_tr):
            if not ok: continue
            train_tokens += SMILES_RE.findall(s) if kind == "char" else s.split()
        self.vocab = Vocab(train_tokens, kind)
        self.train_idx = np.flatnonzero(~self.is_dev & self.valid_tr)
        self.dev_idx = np.flatnonzero(self.is_dev & self.valid_tr)
        self.test_idx = np.flatnonzero(self.valid_te)


class SeqDataset(Dataset):
    def __init__(self, rows, idx):
        self.rows = rows; self.idx = np.asarray(idx)

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        s = self.rows.smiles_tr[int(self.idx[i])]
        ids = self.rows.vocab.encode(s, self.rows.max_len)
        return torch.tensor(ids, dtype=torch.long)


def collate(batch):
    L = max(len(x) for x in batch)
    out = torch.full((len(batch), L), PAD, dtype=torch.long)
    for i, x in enumerate(batch):
        out[i, :len(x)] = x
    return out



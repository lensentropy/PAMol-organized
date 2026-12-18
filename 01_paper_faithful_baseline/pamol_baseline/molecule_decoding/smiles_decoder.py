from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn

from rdkit import Chem

# Bracket atoms are kept as one token; two-character elements and ring labels
# must be recognized before their one-character pieces.
_TOKEN_RE = re.compile(
    r"\[[^\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Ca|Al|@@?|%\d{2}|\d|[A-Za-z]|"
    r"\(|\)|\.|=|#|-|\+|\\|/|:|~|\*|\$"
)


def tokenize_smiles(smiles: str) -> list[str]:
    """Tokenize a SMILES string and reject any silently skipped characters."""
    tokens = []
    pos = 0
    for match in _TOKEN_RE.finditer(smiles):
        if match.start() != pos:
            raise ValueError(f"Unsupported SMILES token near position {pos}: {smiles[pos:match.start()+4]!r}")
        tokens.append(match.group(0))
        pos = match.end()
    if pos != len(smiles):
        raise ValueError(f"Unsupported SMILES token near position {pos}: {smiles[pos:]!r}")
    return tokens


def canonicalize_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


@dataclass
class SmilesVocabulary:
    token_to_id: dict[str, int]
    pad_token: str = "<PAD>"
    bos_token: str = "<BOS>"
    eos_token: str = "<EOS>"
    unk_token: str = "<UNK>"

    @classmethod
    def build(cls, smiles: Iterable[str]):
        specials = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
        tokens = set()
        for smi in smiles:
            tokens.update(tokenize_smiles(smi))
        ordered = specials + sorted(tokens)
        return cls({token: i for i, token in enumerate(ordered)})

    @property
    def pad_id(self): return self.token_to_id[self.pad_token]
    @property
    def bos_id(self): return self.token_to_id[self.bos_token]
    @property
    def eos_id(self): return self.token_to_id[self.eos_token]
    @property
    def unk_id(self): return self.token_to_id[self.unk_token]

    def encode(self, smiles: str, max_length: int | None = None) -> list[int]:
        ids = [self.token_to_id.get(t, self.unk_id) for t in tokenize_smiles(smiles)]
        ids = [self.bos_id] + ids + [self.eos_id]
        if max_length is not None and len(ids) > max_length:
            raise ValueError(f"SMILES token length {len(ids)} exceeds max_length={max_length}")
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        tokens = []
        id_to_token = {i: token for token, i in self.token_to_id.items()}
        for idx in ids:
            idx = int(idx)
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            if idx == self.unk_id:
                return ""
            token = id_to_token.get(idx)
            if token is None:
                return ""
            tokens.append(token)
        return "".join(tokens)

    def to_dict(self):
        return {"token_to_id": self.token_to_id, "pad_token": self.pad_token,
                "bos_token": self.bos_token, "eos_token": self.eos_token,
                "unk_token": self.unk_token}

    @classmethod
    def from_dict(cls, value):
        return cls(token_to_id={str(k): int(v) for k, v in value["token_to_id"].items()},
                   pad_token=value.get("pad_token", "<PAD>"),
                   bos_token=value.get("bos_token", "<BOS>"),
                   eos_token=value.get("eos_token", "<EOS>"),
                   unk_token=value.get("unk_token", "<UNK>"))


class MorganPhyschemSmilesDecoder(nn.Module):
    """Autoregressive GRU decoder conditioned on the 512-d paper F_m vector.

    This is a supplementary engineering decoder: neither this architecture nor
    its training recipe/weights are supplied by the PAMol paper or its public
    GitHub repository.
    """
    def __init__(self, vocab_size: int, latent_dim: int = 512,
                 embedding_dim: int = 256, hidden_dim: int = 512,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.gru = nn.GRU(input_size=embedding_dim + latent_dim,
                          hidden_size=hidden_dim, num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def _initial_hidden(self, latent):
        hidden = torch.tanh(self.latent_to_hidden(latent))
        return hidden.view(latent.shape[0], self.num_layers, self.hidden_dim).transpose(0, 1).contiguous()

    def forward(self, latent, input_ids):
        if latent.ndim != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"latent must be [B,{self.latent_dim}], got {tuple(latent.shape)}")
        if input_ids.ndim != 2 or input_ids.shape[0] != latent.shape[0]:
            raise ValueError("input_ids must be [B,T] and batch-aligned with latent")
        emb = self.embedding(input_ids)
        z = latent.unsqueeze(1).expand(-1, input_ids.shape[1], -1)
        out, _ = self.gru(torch.cat([emb, z], dim=-1), self._initial_hidden(latent))
        return self.output(out)

    @torch.no_grad()
    def generate(self, latent, bos_id: int, eos_id: int, max_length: int = 160):
        if latent.ndim != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"latent must be [B,{self.latent_dim}], got {tuple(latent.shape)}")
        batch = latent.shape[0]
        hidden = self._initial_hidden(latent)
        current = torch.full((batch, 1), int(bos_id), dtype=torch.long, device=latent.device)
        generated = torch.full((batch, max_length), 0, dtype=torch.long, device=latent.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=latent.device)
        for step in range(max_length):
            emb = self.embedding(current)
            out, hidden = self.gru(torch.cat([emb, latent.unsqueeze(1)], dim=-1), hidden)
            next_id = self.output(out[:, -1]).argmax(dim=-1)
            next_id = torch.where(finished, torch.zeros_like(next_id), next_id)
            generated[:, step] = next_id
            finished |= next_id.eq(eos_id)
            current = next_id.unsqueeze(1)
            if bool(finished.all()):
                break
        return generated


def decode_latent_batch(model: MorganPhyschemSmilesDecoder, latent: torch.Tensor,
                        vocab: SmilesVocabulary, max_length: int = 160):
    model.eval()
    token_ids = model.generate(latent, vocab.bos_id, vocab.eos_id, max_length=max_length)
    decoded = []
    for row in token_ids.detach().cpu().tolist():
        raw = vocab.decode(row)
        if not raw:
            decoded.append(None)
            continue
        try:
            decoded.append(canonicalize_smiles(raw))
        except Exception:
            decoded.append(None)
    return decoded

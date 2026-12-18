"""S1-S5 pocket-molecule matching networks for Round 9-12.

Molecule side defaults to real DDC latents (not decoded SMILES), so the matching
score is differentiable w.r.t. a generator latent.  Pocket side uses cached
protein embeddings; S4 additionally uses per-residue graph tokens.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class PocketMLP(nn.Module):
    def __init__(self, in_dim=640, d=512):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d), nn.GELU(),
                                 nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, x):
        return self.net(x)


class MolMLP(nn.Module):
    def __init__(self, in_dim=512, d=512):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d), nn.GELU(),
                                 nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, x):
        return self.net(x)


class GraphTokenEncoder(nn.Module):
    """Small GCN over the 34-d pocket graph; returns node tokens for S4."""
    def __init__(self, d=128, layers=2):
        super().__init__()
        self.inp = nn.Linear(34, d)
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])

    def forward(self, x, g, mask):
        h = self.inp(x)
        deg = g.sum(-1, keepdim=True).clamp(min=1.0)
        for lin, norm in zip(self.layers, self.norms):
            h = norm(h + F.gelu(lin(torch.bmm(g / deg, h))))
        return h.masked_fill(~mask[..., None], 0.0)


class CrossAttentionMatching(nn.Module):
    def __init__(self, seq_dim=640, mol_dim=512, d=128, heads=4):
        super().__init__()
        self.graph = GraphTokenEncoder(d)
        self.mol = nn.Linear(mol_dim, d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.seq = PocketMLP(seq_dim, d)  # fallback / auxiliary

    def forward(self, seq, mol, graph=None):
        q = self.mol(mol)[:, None]
        if graph is None:
            k = self.seq(seq)[:, None]
        else:
            k = self.graph(*graph)
        a, _ = self.attn(q, k, k, need_weights=False)
        h = self.norm(q + a)[:, 0]
        return self.score(torch.cat([h, self.mol(mol)], -1))[:, 0]


class MatchingNet(nn.Module):
    """S1 cosine, S2 concat-MLP, S3 bilinear, S4 cross-attn, S5 dual-tower."""
    def __init__(self, kind="s1", seq_dim=640, mol_dim=512, d=512):
        super().__init__()
        assert kind in {"s1", "s2", "s3", "s4", "s5"}
        self.kind = kind
        self.pocket = PocketMLP(seq_dim, d)
        self.mol = MolMLP(mol_dim, d)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        if kind in {"s2", "s3"}:
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1)) if kind == "s2" else None
            self.bilinear = nn.Bilinear(d, d, 1) if kind == "s3" else None
        if kind == "s4":
            self.cross = CrossAttentionMatching(seq_dim, mol_dim, d=128)

    def embed(self, seq, mol, graph=None):
        p = self.pocket(seq)
        m = self.mol(mol)
        return p, m

    def forward(self, seq, mol, graph=None):
        if self.kind == "s4":
            return self.cross(seq, mol, graph)
        p, m = self.embed(seq, mol)
        p = F.normalize(p, dim=-1)
        m = F.normalize(m, dim=-1)
        if self.kind == "s1" or self.kind == "s5":
            return (p * m).sum(-1) * self.logit_scale.exp()
        if self.kind == "s2":
            return self.head(torch.cat([p, m], -1))[:, 0]
        return self.bilinear(p, m)[:, 0]


def info_nce(p, m, temperature=0.07):
    """Symmetric in-batch InfoNCE when square; one-way when shapes differ."""
    logits = p @ m.t() / temperature
    labels = torch.arange(len(p), device=p.device)
    if len(p) == len(m):
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
    return F.cross_entropy(logits, labels)


def bce_pair(pos_score, neg_scores, label_smoothing=0.0):
    pos = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score) * (1 - label_smoothing))
    neg = F.binary_cross_entropy_with_logits(neg_scores, torch.zeros_like(neg_scores) + label_smoothing)
    return 0.5 * (pos + neg)



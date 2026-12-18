"""Frozen paper-faithful HGNN + MCF and condition head for PAMol-ModuleLab.

The MCF weights are the prior reproduction's exact 1.13B checkpoint.  This lab
does not modify them: encoders/adapters are trained through the frozen network.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class HGNN(nn.Module):
    """Two HGNN convolutions (paper Eq. 3) + mean pooling -> 768."""

    def __init__(self, in_dim=34, hidden=256, output=768, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Linear(in_dim, hidden)
        self.conv2 = nn.Linear(hidden, output)
        self.dropout = dropout

    def forward(self, x, g):
        # x: (N,34), g: (N,N) normalized hypergraph propagation matrix
        z = F.relu(g @ self.conv1(x))
        z = F.dropout(z, p=self.dropout, training=self.training)
        return (g @ self.conv2(z)).mean(dim=0)


class MCF(nn.Module):
    """Paper MCF (Eqs. 4-9), exact public-repo parameterization.

    h = W_h P_h, s = W_s P_s
    C = h outer s, C_rev = s outer h
    two local CNN branches + two dense global branches + scalar branch
    F_p = LayerNorm(MLP([h, s, Fwd, Bwd, h*s]))
    The checkpoint's last layer was trained with output 768 (pre-paper-Fp-512
    interface); the condition head maps it to 512.
    """

    def __init__(self, dim=768):
        super().__init__()
        self.dim = dim
        self.structure_proj = nn.Linear(dim, dim)
        self.sequence_proj = nn.Linear(dim, dim)
        self.conv1 = nn.Sequential(nn.Conv2d(1, 8, 5), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(8, 8, 5), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        local_dim = ((dim - 4) // 2 - 4) // 2
        if local_dim <= 0:
            raise ValueError("MCF input dim too small")
        flatten = 8 * local_dim * local_dim
        self.local_linear = nn.Sequential(nn.Linear(flatten, dim), nn.ReLU())
        self.global_forward = nn.Linear(dim * dim, dim)
        self.global_reverse = nn.Linear(dim * dim, dim)
        self.local_global_forward = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU())
        self.local_global_reverse = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU())
        self.scalar = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(5 * dim, dim), nn.ReLU())
        # Present in the prior checkpoint; not used by the 768-d interface.
        self.paper_fp_512 = nn.Linear(dim, 512)

    def _head(self, matrix, glob, join):
        b = matrix.shape[0]
        z = self.conv2(self.conv1(matrix.unsqueeze(1)))
        z = self.local_linear(z.reshape(b, -1))
        g = glob(matrix.reshape(b, -1))
        return join(torch.cat([z, g], dim=-1))

    def forward(self, structure, sequence):
        if structure.ndim == 1:
            structure = structure[None]
        if sequence.ndim == 1:
            sequence = sequence[None]
        h = self.structure_proj(structure)
        s = self.sequence_proj(sequence)
        mat = h.unsqueeze(2) * s.unsqueeze(1)
        rev = s.unsqueeze(2) * h.unsqueeze(1)
        fwd = self._head(mat, self.global_forward, self.local_global_forward)
        bwd = self._head(rev, self.global_reverse, self.local_global_reverse)
        scalar = self.scalar(h * s)
        out = self.fusion(torch.cat([h, s, fwd, bwd, scalar], dim=-1))
        return out


class PocketConditionHead(nn.Module):
    """Trainable 768 -> 512 condition head; the only non-frozen module in E0."""

    def __init__(self, in_dim=768, out_dim=512, hidden=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, fp):
        return self.net(fp)


def load_frozen_mcf(checkpoint: str | Path, device="cuda"):
    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    if cfg.get("mode") not in ("exact", "b0"):
        raise ValueError(f"expected the exact MCF checkpoint, got mode={cfg.get('mode')!r}")
    hgnn = HGNN(in_dim=34, hidden=256, output=768)
    mcf = MCF(dim=768)
    sd = ck["model"]
    hgnn.load_state_dict({k[len("hgnn."):]: v for k, v in sd.items() if k.startswith("hgnn.")}, strict=True)
    mcf.load_state_dict({k[len("mcf."):]: v for k, v in sd.items() if k.startswith("mcf.")}, strict=True)
    hgnn.eval().to(device)
    mcf.eval().to(device)
    for p in hgnn.parameters():
        p.requires_grad_(False)
    for p in mcf.parameters():
        p.requires_grad_(False)
    return hgnn, mcf

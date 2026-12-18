"""Graph pocket encoder + DDC-latent molecule encoder for B/C training."""
from __future__ import annotations

import torch
from torch import nn

from pmlab.encoders import build_encoder
from .matching_models import MolMLP


class GraphMatchNet(nn.Module):
    def __init__(self, kind="sage", mode="nce", d=512):
        super().__init__()
        self.kind = kind
        self.mode = mode
        self.pocket = build_encoder(kind)[0]
        self.pocket_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d), nn.GELU(), nn.Linear(d, d))
        self.mol = MolMLP(512, d)
        if mode == "bce":
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.logit_scale = nn.Parameter(torch.tensor(2.659))

    def forward(self, graph, mol):
        p = self.pocket_proj(self.pocket(graph["x"], graph["g"], graph["mask"], graph["coords"]))
        m = self.mol(mol)
        if self.mode == "bce":
            return self.head(torch.cat([p, m], -1))[:, 0], p, m
        return None, p, m

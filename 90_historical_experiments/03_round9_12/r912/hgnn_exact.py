"""Paper-faithful building blocks for PAMol, with explicit approximation labels.

HGNN768: dense hypergraph convolution on the released g (already a normalized
H W H^T-style matrix), two layers, 768-d node features, masked mean pooling.
MCFLowRank: cross-matrix + local CNN + global flatten + scalar path, using a
64-d projection for the 768x768 cross matrix. Full 768x768 would allocate
~0.45B parameters in the flatten/fc path; this is an explicit low-rank
engineering completion, not the exact official parameterization.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


def masked_pool(h, mask):
    return (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)


class HGNNLayer(nn.Module):
    def __init__(self, cin, cout):
        super().__init__(); self.lin = nn.Linear(cin, cout)
    def forward(self, x, g, mask):
        h = torch.bmm(g, x)
        h = F.relu(self.lin(h))
        return h * mask[..., None]


class HGNN768(nn.Module):
    def __init__(self, cin=34, hid=256, d=768):
        super().__init__(); self.l1 = HGNNLayer(cin, hid); self.l2 = HGNNLayer(hid, d)
    def forward(self, x, g, mask):
        h = self.l1(x, g, mask); h = self.l2(h, g, mask)
        return masked_pool(h, mask)  # [B,768]


class MCFLowRank(nn.Module):
    def __init__(self, seq_dim=768, d=768, rank=64, cond=512):
        super().__init__()
        self.h_proj = nn.Linear(d, rank); self.s_proj = nn.Linear(seq_dim, rank)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 5, padding=2), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU(),
            nn.Conv2d(8, 8, 5, padding=2), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        out = rank // 4
        self.local = nn.Sequential(nn.Flatten(), nn.Linear(8 * out * out, cond), nn.ReLU())
        self.glob = nn.Sequential(nn.Flatten(), nn.Linear(rank * rank, cond), nn.ReLU())
        self.scalar = nn.Sequential(nn.Linear(rank, cond), nn.ReLU())
        self.fuse = nn.Sequential(nn.Linear(3 * cond, cond), nn.LayerNorm(cond), nn.GELU(), nn.Linear(cond, cond))
        self.cond_mle = nn.Sequential(nn.LayerNorm(cond), nn.Linear(cond, cond))
    def forward(self, struct, seq):
        h = self.h_proj(struct); s = self.s_proj(seq)
        C = h[:, :, None] * s[:, None, :]
        local = self.local(self.conv(C[:, None]))
        glob = self.glob(C)
        sc = self.scalar(h * s)
        return self.cond_mle(self.fuse(torch.cat([local, glob, sc], -1)))

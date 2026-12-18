"""Paper-Spec and Code-Spec full MCF implementations.

Paper-Spec (IJCAI-25 eq.4-9):
  h = W_h P_h + b_h, s = W_s P_s + b_s
  C_i = h_i (x) s_i              # full 768x768 outer product
  F_local  = ReLU(Pooling(Conv(C_i)))
  F_global = Linear(flatten(C_i))
  F_lg     = MLP(Concat(F_local, F_global))
  F_sc     = MLP(h_i * s_i)      # Hadamard
  F_p      = MLP(Concat(F_lg, F_sc)) -> 512

The paper does not explicitly specify the hidden widths of Flg/Fsc, the
pooling kernel order, or whether i indexes residues or whole-pocket vectors.
Official `utils/crossfusion.py` uses whole-pocket 768-d vectors and a reverse
branch, and outputs 768; this file keeps Paper-Spec and Code-Spec separate.

This file does NOT use low-rank compression, concat-instead-of-outer-product,
cross-attention, or a small MLP substitution.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


def _local_branch(d: int, width: int = 8) -> nn.Sequential:
    # 768 -> conv5 764 -> pool2 382 -> conv5 378 -> pool2 189
    return nn.Sequential(
        nn.Conv2d(1, width, 5), nn.BatchNorm2d(width), nn.MaxPool2d(2), nn.ReLU(),
        nn.Conv2d(width, width, 5), nn.BatchNorm2d(width), nn.MaxPool2d(2), nn.ReLU(),
    )


def _mlp(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(cin, cout), nn.ReLU(), nn.Linear(cout, cout), nn.ReLU())


class PaperMCF(nn.Module):
    """Exact full outer-product MCF from eq.4-9, single cross matrix, Fp=512."""

    def __init__(self, d: int = 768, cond: int = 512):
        super().__init__(); self.d = d; self.cond = cond
        self.conv = _local_branch(d)
        side = ((d - 4) // 2 - 4) // 2
        self.local_dim = 8 * side * side
        self.local_fc = nn.Linear(self.local_dim, d)
        self.global_fc = nn.Linear(d * d, d)
        self.flg = _mlp(2 * d, d)
        self.fsc = _mlp(d, d)
        self.out = nn.Linear(2 * d, cond)

    def forward(self, h: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if h.shape[-1] != self.d or s.shape[-1] != self.d:
            raise ValueError(f"expected d={self.d}, got {h.shape} / {s.shape}")
        C = h[:, :, None] * s[:, None, :]             # full 768x768 outer product
        local = self.conv(C[:, None]).flatten(1)
        local = F.relu(self.local_fc(local))
        glob = self.global_fc(C.flatten(1))
        flg = self.flg(torch.cat([local, glob], -1))
        fsc = self.fsc(h * s)                        # Hadamard, required
        return self.out(torch.cat([flg, fsc], -1))   # 512


class CodeSpecMCF(nn.Module):
    """Official-code-style 768-d MCF with reverse branch and raw h/s concat.

    Kept separate from PaperMCF. This is Code-Spec, not a replacement of F0.
    """

    def __init__(self, d: int = 768, out: int = 768):
        super().__init__(); self.d = d; self.out_dim = out
        self.conv = _local_branch(d)
        side = ((d - 4) // 2 - 4) // 2
        self.local_dim = 8 * side * side
        self.fc1 = nn.Linear(self.local_dim, d)
        self.fc_global = nn.Linear(d * d + d, d)
        self.fc_global_rev = nn.Linear(d * d + d, d)
        self.multi = nn.Linear(d, d)
        self.fc_cross = nn.Linear(5 * d, 2 * d)
        self.final = nn.Linear(2 * d, out)

    def _branch(self, C, raw):
        conv = F.relu(self.fc1(self.conv(C[:, None]).flatten(1)))
        glob = self.fc_global(torch.cat([conv, C.flatten(1)], -1))
        return F.relu(glob)

    def forward(self, h, s):
        C = h[:, :, None] * s[:, None, :]
        Cr = s[:, :, None] * h[:, None, :]
        pre = self._branch(C, h)
        rev = F.relu(self.fc_global_rev(torch.cat([F.relu(self.fc1(self.conv(Cr[:, None]).flatten(1))), Cr.flatten(1)], -1)))
        sc = F.relu(self.multi(h * s))
        z = torch.cat([h, s, pre, rev, sc], -1)
        return self.final(self.fc_cross(z))

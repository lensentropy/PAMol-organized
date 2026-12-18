from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PaperHGNN(nn.Module):
    """Two hypergraph convolutions that retain one feature vector per residue.

    Implements the propagation form in paper Eq. (3). Residue-level outputs
    are retained because the paper's MCF constructs a cross matrix for each
    aligned residue row. Pocket pooling is applied after row-wise MCF.
    """
    def __init__(self, in_dim=34, hidden=256, out_dim=768, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.dropout = float(dropout)

    def forward(self, x, g, mask):
        h = torch.bmm(g, self.fc1(x))
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = torch.bmm(g, self.fc2(h))
        return F.relu(h) * mask.unsqueeze(-1)


class PaperMCF(nn.Module):
    """Residue-wise implementation of paper Eq. (4)-(9).

    For each aligned residue i, constructs C_i = h_i outer s_i, computes
    local CNN and global flattened-linear features, computes the Hadamard
    scalar branch, projects to 512-d, then masked-mean pools residue outputs
    to one pocket condition F_p. CNN widths/kernel sizes and MLP hidden widths
    are not fully specified in the paper and are explicit implementation
    choices documented in README.
    """
    def __init__(self, dim=768, cond_dim=512, conv_channels=8, residue_chunk_size=4):
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.residue_chunk_size = int(residue_chunk_size)
        self.shared_proj = nn.Linear(dim, dim)
        self.conv = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=5),
            nn.BatchNorm2d(conv_channels),
            nn.MaxPool2d(2), nn.ReLU(),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=5),
            nn.BatchNorm2d(conv_channels),
            nn.MaxPool2d(2), nn.ReLU(),
        )
        side = ((dim - 4) // 2 - 4) // 2
        local_flat = conv_channels * side * side
        self.local_fc = nn.Linear(local_flat, dim)
        self.global_fc = nn.Linear(dim * dim, dim)
        self.flg = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(),
                                 nn.Linear(dim, dim), nn.ReLU())
        self.fsc = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(),
                                 nn.Linear(dim, dim), nn.ReLU())
        self.out = nn.Linear(2 * dim, cond_dim)

    def forward(self, structure, sequence, mask):
        if structure.ndim != 3 or sequence.ndim != 3:
            raise ValueError("MCF expects residue-level [B,N,768] structure and sequence features")
        if structure.shape != sequence.shape or structure.shape[-1] != self.dim:
            raise ValueError(f"Expected matching [B,N,{self.dim}] inputs; got {structure.shape}, {sequence.shape}")
        if mask.shape != structure.shape[:2]:
            raise ValueError(f"mask must have shape {structure.shape[:2]}, got {mask.shape}")
        # Eq. (4)-(5) use the same trainable projection W,b for both modalities.
        h = self.shared_proj(structure)
        s = self.shared_proj(sequence)
        valid_h = h[mask]
        valid_s = s[mask]
        if valid_h.shape[0] == 0:
            raise ValueError("MCF received a batch with no valid residues")
        row_outputs = []
        # Chunking bounds temporary C_i memory without changing the full
        # 768x768 cross matrix or the full-rank global Linear layer.
        for start in range(0, valid_h.shape[0], self.residue_chunk_size):
            hi = valid_h[start:start + self.residue_chunk_size]
            si = valid_s[start:start + self.residue_chunk_size]
            cross = hi.unsqueeze(-1) * si.unsqueeze(-2)  # [R,768,768]
            local = self.conv(cross.unsqueeze(1)).flatten(1)
            local = F.relu(self.local_fc(local))
            global_feature = self.global_fc(cross.flatten(1))
            flg = self.flg(torch.cat([local, global_feature], dim=-1))
            fsc = self.fsc(hi * si)
            row_outputs.append(self.out(torch.cat([flg, fsc], dim=-1)))
        valid_output = torch.cat(row_outputs, dim=0)
        residue_output = structure.new_zeros((*mask.shape, self.cond_dim))
        residue_output[mask] = valid_output
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1).to(residue_output.dtype)
        return residue_output.sum(dim=1) / denom


class PocketConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.hgnn = PaperHGNN()
        self.mcf = PaperMCF()

    def forward(self, batch):
        ph = self.hgnn(batch["x"], batch["g"], batch["mask"])
        return self.mcf(ph, batch["ps_residue"], batch["mask"])


class PaperMoleculeProjector(nn.Module):
    """Map concatenated Morgan+five-descriptor input to the paper's 512-d F_m.

    The paper describes an MLP to produce the 512-d F_m vector but does not
    specify hidden widths/depth. This implementation uses a two-layer MLP
    (input -> 1024 -> 512, ReLU); this is an explicit engineering choice.
    """
    def __init__(self, input_dim=2053, output_dim=512):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.projection = nn.Sequential(
            nn.Linear(self.input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, self.output_dim),
        )
        # Descriptor scaling is fitted on the decoder-training molecules only.
        # Morgan bits remain in their original binary [0,1] representation.
        self.register_buffer("feature_mean", torch.zeros(self.input_dim))
        self.register_buffer("feature_scale", torch.ones(self.input_dim))

    @torch.no_grad()
    def set_feature_normalization(self, mean, scale):
        mean = torch.as_tensor(mean, dtype=self.feature_mean.dtype, device=self.feature_mean.device)
        scale = torch.as_tensor(scale, dtype=self.feature_scale.dtype, device=self.feature_scale.device)
        if mean.shape != self.feature_mean.shape or scale.shape != self.feature_scale.shape:
            raise ValueError("Feature normalization vectors must match projector input_dim")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Feature normalization must be finite with strictly positive scales")
        self.feature_mean.copy_(mean)
        self.feature_scale.copy_(scale)

    def forward(self, features):
        if features.ndim != 2 or features.shape[-1] != self.input_dim:
            raise ValueError(f"Expected molecule input [B,{self.input_dim}], got {features.shape}")
        normalized = (features - self.feature_mean) / self.feature_scale
        return self.projection(normalized)


class PaperGenerator(nn.Module):
    """Original 3-linear-layer conditional MLP, using paper's 512-d Fp."""
    def __init__(self, noise_dim=512, cond_dim=512, out_dim=512):
        super().__init__()
        self.noise_dim = noise_dim
        self.cond_dim = cond_dim
        self.net = nn.Sequential(
            nn.Linear(noise_dim + cond_dim, 512),
            nn.BatchNorm1d(512, 0.8), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256, 0.8), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, out_dim),
        )

    def forward(self, z, condition):
        if z.shape[-1] != self.noise_dim or condition.shape[-1] != self.cond_dim:
            raise ValueError(f"Expected z={self.noise_dim}, condition={self.cond_dim}; got {z.shape}, {condition.shape}")
        return self.net(torch.cat([z, condition], dim=-1))


class UnsupervisedDiscriminator(nn.Module):
    def __init__(self, in_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, molecule):
        return self.net(molecule)


class SupervisedDiscriminator(nn.Module):
    def __init__(self, molecule_dim=512, condition_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(molecule_dim + condition_dim, 512), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, molecule, condition):
        return self.net(torch.cat([molecule, condition], dim=-1))


def combined_score(d, sd, molecule, condition):
    return (d(molecule) + sd(molecule, condition)) / 2.0


def gradient_penalty(d, sd, real, fake, condition):
    alpha = torch.rand(real.shape[0], 1, device=real.device, dtype=real.dtype)
    interpolated = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    score = combined_score(d, sd, interpolated, condition)
    gradients = torch.autograd.grad(
        outputs=score,
        inputs=interpolated,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.reshape(gradients.shape[0], -1)
    return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()

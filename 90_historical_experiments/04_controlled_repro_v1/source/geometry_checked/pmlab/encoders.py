"""Trainable encoder replacements E1-E8.

All graph encoders consume the same pocket graph cache (x Nx34, g NxN, CA or
spectral coordinates) and return a 768-d structure vector.  Sequence encoders
return a 768-d sequence vector.  A trainable affine aligner maps the new
encoder into the frozen MCF input space; the MCF itself is unchanged.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import VOCAB


# --------------------------------------------------------------------------- #
# Structure encoders
# --------------------------------------------------------------------------- #
def _row_norm(g, mask):
    denom = g.sum(-1, keepdim=True).clamp(min=1e-6)
    a = g / denom
    return a * mask[:, :, None] * mask[:, None, :]


class GCNEncoder(nn.Module):
    """Dense two-layer GCN on the pocket hypergraph's node graph."""

    def __init__(self, out_dim=768, hidden=256):
        super().__init__()
        self.norm = nn.LayerNorm(34)
        self.inp = nn.Linear(34, hidden)
        self.l1 = nn.Linear(hidden, hidden)
        self.l2 = nn.Linear(hidden, out_dim)
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(out_dim)

    def forward(self, x, g, mask, coords=None):
        h = self.inp(self.norm(x))
        a = _row_norm(g, mask)
        z = F.gelu(self.l1(a @ h))
        z = self.ln1(z + h)
        z = self.ln2(self.l2(a @ z))
        z = z * mask[..., None]
        denom = mask.sum(1, keepdim=True).clamp(min=1.0)
        return z.sum(1) / denom


class GATEncoder(nn.Module):
    """Dense multi-head graph attention with mask-aware edge bias."""

    def __init__(self, out_dim=768, hidden=256, heads=8):
        super().__init__()
        assert hidden % heads == 0
        self.h = hidden
        self.heads = heads
        self.d = hidden // heads
        self.norm = nn.LayerNorm(34)
        self.inp = nn.Linear(34, hidden)
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.o = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, out_dim)
        self.lnorm_out = nn.LayerNorm(out_dim)

    def _layer(self, h, g, mask):
        b, n, _ = h.shape
        q = self.q(h).view(b, n, self.heads, self.d).transpose(1, 2)
        k = self.k(h).view(b, n, self.heads, self.d).transpose(1, 2)
        v = self.v(h).view(b, n, self.heads, self.d).transpose(1, 2)
        score = (q @ k.transpose(-1, -2)) / math.sqrt(self.d)
        edge = (g > 0) & mask[:, None, :]
        score = score.masked_fill(~edge[:, None, :, :], -1e4)
        att = torch.softmax(score, dim=-1)
        z = (att @ v).transpose(1, 2).reshape(b, n, self.h)
        return self.ln1(h + self.o(z))

    def forward(self, x, g, mask, coords=None):
        h = self.inp(self.norm(x))
        h = self._layer(h, g, mask)
        h = self._layer(h, g, mask)
        h = self.lnorm_out(self.out(h)) * mask[..., None]
        denom = mask.sum(1, keepdim=True).clamp(min=1.0)
        return h.sum(1) / denom


class SAGEEncoder(nn.Module):
    """Two-layer GraphSAGE (self + normalized neighbour mean)."""

    def __init__(self, out_dim=768, hidden=256):
        super().__init__()
        self.norm = nn.LayerNorm(34)
        self.inp = nn.Linear(34, hidden)
        self.self1 = nn.Linear(hidden, hidden)
        self.neigh1 = nn.Linear(hidden, hidden)
        self.self2 = nn.Linear(hidden, out_dim)
        self.neigh2 = nn.Linear(hidden, out_dim)
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(out_dim)

    def forward(self, x, g, mask, coords=None):
        h = self.inp(self.norm(x))
        a = _row_norm(g, mask)
        z = F.gelu(self.self1(h) + self.neigh1(a @ h))
        z = self.ln1(z)
        z = self.ln2(self.self2(z) + self.neigh2(a @ z))
        z = z * mask[..., None]
        denom = mask.sum(1, keepdim=True).clamp(min=1.0)
        return z.sum(1) / denom


class EGNNEncoder(nn.Module):
    """E(3)-style message passing over the pocket contact graph.

    Coordinates are true CA coordinates for 1,094/1,115 train pockets and
    45/47 test rows; the remaining pockets use Laplacian spectral coordinates
    (recorded in the data manifest).
    """

    def __init__(self, out_dim=768, hidden=256, layers=3):
        super().__init__()
        self.norm = nn.LayerNorm(34)
        self.inp = nn.Linear(34, hidden)
        self.layers = nn.ModuleList()
        self.coord_mlps = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(nn.Sequential(
                nn.Linear(2 * hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
            ))
            self.coord_mlps.append(nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1)))
        self.ln = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, out_dim)
        self.out_ln = nn.LayerNorm(out_dim)

    def forward(self, x, g, mask, coords=None):
        h = self.inp(self.norm(x))
        if coords is None:
            raise ValueError("EGNN requires aligned 3-D residue coordinates")
        a = _row_norm(g, mask)
        for mlp, cmp in zip(self.layers, self.coord_mlps):
            diff = coords[:, :, None, :] - coords[:, None, :, :]       # B,N,N,3
            d2 = (diff ** 2).sum(-1, keepdim=True)
            hi = h[:, :, None, :].expand(-1, -1, h.size(1), -1)
            hj = h[:, None, :, :].expand(-1, h.size(1), -1, -1)
            m = mlp(torch.cat([hi, hj, d2], dim=-1)) * a[..., None]
            agg = m.sum(2)
            h = self.ln(h + agg)
            w = cmp(m).squeeze(-1) * a
            coords = coords + (w[..., None] * diff).sum(2)
        h = self.out_ln(self.out(h)) * mask[..., None]
        denom = mask.sum(1, keepdim=True).clamp(min=1.0)
        return h.sum(1) / denom


# --------------------------------------------------------------------------- #
# Sequence encoders
# --------------------------------------------------------------------------- #
class BiLSTMEncoder(nn.Module):
    def __init__(self, out_dim=768, emb=64, hidden=192, layers=2):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, seqs=None, ids=None, mask=None):
        e = self.emb(ids)
        h, _ = self.lstm(e)
        m = mask[..., None].float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.ln(self.out(pooled))


class TransformerSeqEncoder(nn.Module):
    def __init__(self, out_dim=768, d_model=512, layers=6, heads=8, ff=2048, max_len=1024):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout=0.1, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d_model, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, seqs=None, ids=None, mask=None):
        h = self.emb(ids) + self.pos[:, : ids.size(1)]
        h = self.enc(h, src_key_padding_mask=~mask.bool())
        m = mask[..., None].float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.ln(self.out(pooled))


class ESM2Encoder(nn.Module):
    """Frozen ESM-2 150M + trainable 768->768 projection."""

    def __init__(self, out_dim=768, model_name="facebook/esm2_t30_150M_UR50D", freeze=True):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name)
        self.freeze = freeze
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()
        self.out = nn.Linear(self.backbone.config.hidden_size, out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.model_name = model_name

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, seqs=None, ids=None, mask=None):
        tok = self.tokenizer(list(seqs), return_tensors="pt", padding=True, truncation=True, max_length=1024)
        tok = {k: v.to(next(self.out.parameters()).device) for k, v in tok.items()}
        if self.freeze:
            with torch.no_grad():
                out = self.backbone(**tok).last_hidden_state
        else:
            out = self.backbone(**tok).last_hidden_state
        m = tok["attention_mask"][..., None].float()
        # exclude CLS/EOS from the mean
        m[:, 0] = 0
        m[torch.arange(m.size(0)), tok["attention_mask"].sum(1) - 1] = 0
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.ln(self.out(pooled))


class ProtT5Encoder(nn.Module):
    """Frozen ProtT5 encoder + trainable 1024->768 projection."""

    def __init__(self, out_dim=768, model_name="Rostlab/prot_t5_xl_uniref50", freeze=True):
        super().__init__()
        from transformers import T5EncoderModel, T5Tokenizer
        self.tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
        self.backbone = T5EncoderModel.from_pretrained(model_name)
        self.freeze = freeze
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()
        self.out = nn.Linear(self.backbone.config.d_model, out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.model_name = model_name

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, seqs=None, ids=None, mask=None):
        texts = [" ".join(s) for s in seqs]
        tok = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        tok = {k: v.to(next(self.out.parameters()).device) for k, v in tok.items()}
        if self.freeze:
            with torch.no_grad():
                out = self.backbone(**tok).last_hidden_state
        else:
            out = self.backbone(**tok).last_hidden_state
        m = tok["attention_mask"][..., None].float()
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.ln(self.out(pooled))


# --------------------------------------------------------------------------- #
# Alignment and pipeline
# --------------------------------------------------------------------------- #
class FeatureAligner(nn.Module):
    """Trainable affine map from encoder space to the frozen MCF input scale."""

    def __init__(self, dim=768, target_mean=None):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        if target_mean is not None:
            self.lin.bias.data.copy_(torch.as_tensor(target_mean, dtype=torch.float32))
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        return self.lin(self.ln(x))


class CachedProjectionEncoder(nn.Module):
    """Trainable projection on frozen ESM-2/ProtT5 sequence embeddings."""

    def __init__(self, in_dim, out_dim=768, hidden=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


GRAPH_ENCODERS = {
    "gcn": GCNEncoder, "gat": GATEncoder, "sage": SAGEEncoder, "egnn": EGNNEncoder,
}
SEQ_ENCODERS = {
    "bilstm": BiLSTMEncoder, "transformer": TransformerSeqEncoder,
    "esm2": ESM2Encoder, "prott5": ProtT5Encoder,
}


def build_encoder(name: str):
    name = name.lower()
    if name in GRAPH_ENCODERS:
        return GRAPH_ENCODERS[name](), "structure"
    if name in SEQ_ENCODERS:
        return SEQ_ENCODERS[name](), "sequence"
    raise KeyError(name)

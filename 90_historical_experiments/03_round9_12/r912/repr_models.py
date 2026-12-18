"""SMILES LSTM / Transformer / SELFIES Transformer / VAE autoencoders."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class LSTMAE(nn.Module):
    def __init__(self, vocab, latent=512, emb=64, hid=256, vae=False, dec_layers=2):
        super().__init__()
        self.vocab = vocab; self.latent = latent; self.vae = vae; self.dec_layers = dec_layers
        self.emb = nn.Embedding(len(vocab.itos), emb, padding_idx=0)
        self.enc = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.to_z = nn.Linear(2 * hid, latent)
        self.z_norm = nn.LayerNorm(latent)
        if vae:
            self.to_mu = nn.Linear(latent, latent); self.to_lv = nn.Linear(latent, latent)
        self.z2h = nn.Linear(latent, dec_layers * hid)
        self.z2c = nn.Linear(latent, dec_layers * hid)
        self.dec = nn.LSTM(emb, hid, num_layers=dec_layers, batch_first=True)
        self.out = nn.Linear(hid, len(vocab.itos))

    def encode(self, x):
        h, _ = self.enc(self.emb(x))
        lens = (x != 0).sum(1).clamp(min=1) - 1
        h = h[torch.arange(x.size(0), device=x.device), lens]
        z = self.z_norm(self.to_z(h))
        if self.vae:
            return self.to_mu(z), self.to_lv(z)
        return z, None

    def decode(self, z, y):
        h = self.z2h(z).view(z.size(0), self.dec_layers, -1).permute(1, 0, 2).contiguous()
        c = self.z2c(z).view(z.size(0), self.dec_layers, -1).permute(1, 0, 2).contiguous()
        o, _ = self.dec(self.emb(y), (h, c))
        return self.out(o)

    def forward(self, x):
        y = x[:, :-1]
        z, lv = self.encode(x)
        mu = z
        if self.vae:
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        logits = self.decode(z, y)
        return logits, mu, lv

class TransformerAE(nn.Module):
    def __init__(self, vocab, latent=512, d=256, layers=4, heads=8, max_len=160, vae=False):
        super().__init__()
        self.vocab = vocab; self.latent = latent; self.vae = vae; self.max_len = max_len
        self.tok = nn.Embedding(len(vocab.itos), d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.to_z = nn.Linear(d, latent)
        if vae:
            self.to_mu = nn.Linear(latent, latent); self.to_lv = nn.Linear(latent, latent)
        self.z2m = nn.Linear(latent, d)
        dl = nn.TransformerDecoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True, dropout=0.1)
        self.dec = nn.TransformerDecoder(dl, layers)
        self.out = nn.Linear(d, len(vocab.itos))

    def _mask(self, x):
        return x == 0

    def encode(self, x):
        p = torch.arange(x.size(1), device=x.device)[None]
        h = self.enc(self.tok(x) + self.pos(p), src_key_padding_mask=self._mask(x))
        h = h.masked_fill(self._mask(x)[..., None], 0).sum(1) / (~self._mask(x)).sum(1, keepdim=True).clamp(min=1)
        z = self.to_z(h)
        if self.vae: return self.to_mu(z), self.to_lv(z)
        return z, None

    def decode(self, z, y):
        p = torch.arange(y.size(1), device=y.device)[None]
        h = self.tok(y) + self.pos(p)
        mem = self.z2m(z)[:, None]
        causal = torch.triu(torch.ones(y.size(1), y.size(1), device=y.device, dtype=torch.bool), 1)
        o = self.dec(h, mem, tgt_mask=causal, tgt_key_padding_mask=self._mask(y))
        return self.out(o)

    def forward(self, x):
        y = x[:, :-1]
        z, lv = self.encode(x); mu = z
        if self.vae: z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        return self.decode(z, y), mu, lv


def make_ae(kind, vocab, latent=512, vae=False):
    if kind == "lstm": return LSTMAE(vocab, latent, vae=vae)
    if kind in ("transformer", "selfies"): return TransformerAE(vocab, latent, vae=vae)
    raise KeyError(kind)








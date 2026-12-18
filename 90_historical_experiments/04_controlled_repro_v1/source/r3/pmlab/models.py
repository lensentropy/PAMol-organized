"""Generators and critics for G1-G6 with three F_p condition interfaces.

Condition interfaces (trained end-to-end by the generator's own objective):
  concat : raw F_p (768) concatenated with z
  linear : Linear(768 -> 512)
  mlp    : MLP(768 -> 1024 -> 512)

No c* target is used anywhere in this file.  The training target is the real
molecule representation, i.e. the official ChEMBL DDC latent x (512-d).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ConditionInterface(nn.Module):
    def __init__(self, kind="mlp", in_dim=768):
        super().__init__()
        self.kind = kind
        if kind == "concat":
            self.out_dim = in_dim
            self.net = nn.Identity()
        elif kind == "linear":
            self.out_dim = 512
            self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 512))
        elif kind == "mlp":
            self.out_dim = 512
            self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 1024),
                                     nn.GELU(), nn.Linear(1024, 512))
        else:
            raise KeyError(kind)

    def forward(self, c):
        return self.net(c)


def _tokens(x, n_tokens, d_model):
    # x: (B, D) -> (B, n_tokens, d_model)
    b, d = x.shape
    if d % n_tokens:
        raise ValueError(f"{d} not divisible by {n_tokens}")
    return x.view(b, n_tokens, d // n_tokens)


class TokenBlock(nn.Module):
    """Small transformer over x/condition/time tokens; returns 512-d vector."""

    def __init__(self, d_model=256, layers=4, heads=8, ff=1024, n_tokens=8, cond_dim=512, time_token=False):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.x_proj = nn.Linear(512 // n_tokens, d_model)
        self.c_proj = nn.Linear(cond_dim // 8, d_model)
        self.type_emb = nn.Parameter(torch.zeros(3, d_model))
        self.time_mlp = nn.Sequential(nn.Linear(128, d_model), nn.SiLU(), nn.Linear(d_model, d_model)) if time_token else None
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout=0.1, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 512 // n_tokens))

    def forward(self, x, c, t=None):
        b = x.size(0)
        xt = self.x_proj(_tokens(x, self.n_tokens, 64)) + self.type_emb[0]
        ct = self.c_proj(_tokens(c, 8, c.size(1) // 8)) + self.type_emb[1]
        parts = [xt, ct]
        if self.time_mlp is not None:
            if t is None:
                t = torch.zeros(b, device=x.device)
            tt = self.time_mlp(self._time_embed(t))[:, None, :] + self.type_emb[2]
            parts.append(tt)
        h = self.enc(torch.cat(parts, 1))
        hx = h[:, :self.n_tokens]
        return self.out(hx).reshape(b, 512)

    @staticmethod
    def _time_embed(t, dim=128):
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], 1)


class DeepMLPGenerator(nn.Module):
    """G1: paper's 3-layer MLP [z || cond] -> 512, with a trained condition interface."""

    def __init__(self, cond_kind="mlp", cond_dim=768):
        super().__init__()
        self.cond = ConditionInterface(cond_kind, cond_dim)
        d = 512 + self.cond.out_dim
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.BatchNorm1d(512, 0.8), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 256), nn.BatchNorm1d(256, 0.8), nn.LeakyReLU(0.2, True),
            nn.Linear(256, 512),
        )
        self.out_scale = nn.Parameter(torch.tensor(20.0))

    def forward(self, z, c):
        return self.net(torch.cat([z, self.cond(c)], 1)) * self.out_scale


class OriginalGenerator(nn.Module):
    """The active conditional generator graph in the public PAMol source."""

    def __init__(self):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(768, 512), nn.BatchNorm1d(512, 0.8), nn.LeakyReLU(0.2, True))
        self.cond.out_dim = 512
        self.net = nn.Sequential(
            nn.Linear(1024, 512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 256), nn.BatchNorm1d(256, 0.8), nn.LeakyReLU(0.2, True),
            nn.Linear(256, 512),
        )

    def forward(self, z, c):
        return self.net(torch.cat((z, self.cond(c.float())), dim=1))


class ExtendedMLPGenerator(DeepMLPGenerator):
    """G1 replacement with four hidden layers operating jointly on noise and condition."""

    def __init__(self, cond_kind="mlp"):
        super().__init__(cond_kind)
        self.net = nn.Sequential(
            nn.Linear(512 + self.cond.out_dim, 1024), nn.LayerNorm(1024), nn.LeakyReLU(0.2, True),
            nn.Linear(1024, 768), nn.LayerNorm(768), nn.LeakyReLU(0.2, True),
            nn.Linear(768, 512), nn.LayerNorm(512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.LeakyReLU(0.2, True),
            nn.Linear(256, 512),
        )


class ResMLPGenerator(nn.Module):
    """G2: condition-only base + zero-initialized residual from z."""

    def __init__(self, cond_kind="mlp", cond_dim=768):
        super().__init__()
        self.cond = ConditionInterface(cond_kind, cond_dim)
        d = self.cond.out_dim
        self.base = nn.Sequential(nn.Linear(d, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 512))
        self.res = nn.Sequential(nn.Linear(512 + d, 512), nn.LayerNorm(512), nn.GELU(),
                                 nn.Linear(512, 512))
        nn.init.zeros_(self.res[-1].weight); nn.init.zeros_(self.res[-1].bias)
        self.res_scale = nn.Parameter(torch.tensor(0.1))
        self.out_scale = nn.Parameter(torch.tensor(20.0))

    def forward(self, z, c):
        cc = self.cond(c)
        return (self.base(cc) + self.res_scale * self.res(torch.cat([z, cc], 1))) * self.out_scale


class TransformerGenerator(nn.Module):
    """G3: multi-token conditional Transformer (8 z tokens + 8 condition tokens)."""

    def __init__(self, cond_kind="mlp", cond_dim=768):
        super().__init__()
        self.cond = ConditionInterface(cond_kind, cond_dim)
        self.block = TokenBlock(cond_dim=self.cond.out_dim)
        self.out_scale = nn.Parameter(torch.tensor(20.0))

    def forward(self, z, c):
        return self.block(z, self.cond(c)) * self.out_scale


class ConditionalVAE(nn.Module):
    """G4: conditional VAE with native ELBO, z_dim=64."""

    def __init__(self, cond_kind="mlp", cond_dim=768, z_dim=64):
        super().__init__()
        self.cond = ConditionInterface(cond_kind, cond_dim)
        self.z_dim = z_dim
        d = self.cond.out_dim
        self.enc = nn.Sequential(nn.Linear(512 + d, 1024), nn.GELU(),
                                 nn.Linear(1024, 512), nn.GELU())
        self.mu = nn.Linear(512, z_dim)
        self.logvar = nn.Linear(512, z_dim)
        self.dec = nn.Sequential(nn.Linear(z_dim + d, 512), nn.GELU(),
                                 nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 512))
        self.out_scale = nn.Parameter(torch.tensor(20.0))

    def encode(self, x, c):
        h = self.enc(torch.cat([x, self.cond(c)], 1))
        return self.mu(h), self.logvar(h).clamp(-8, 8)

    def decode(self, z, c):
        return self.dec(torch.cat([z, self.cond(c)], 1)) * self.out_scale

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return self.decode(z, c), mu, logvar

    @torch.no_grad()
    def sample(self, z, c):
        return self.decode(z, c)


class ConditionalDDPM(nn.Module):
    """G5: conditional DDPM with cosine schedule and a proper noise objective."""

    def __init__(self, cond_kind="mlp", cond_dim=768, steps=500):
        super().__init__()
        self.cond = ConditionInterface(cond_kind, cond_dim)
        self.steps = steps
        self.net = TokenBlock(cond_dim=self.cond.out_dim, time_token=True)
        betas = torch.cos(torch.linspace(0, math.pi / 2, steps + 1)) ** 2
        betas = (1 - betas / betas[0]).clamp(1e-4, 0.999)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1 - betas)
        self.register_buffer("abar", torch.cumprod(1 - betas, 0).clamp(min=1e-4))

    def q_sample(self, x0, t, noise):
        a = self.abar[t][:, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def forward(self, x0, c):
        b = x0.size(0)
        t = torch.randint(0, self.steps, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred = self.net(xt, self.cond(c), t.float() / self.steps)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample(self, z, c, steps=None):
        steps = steps or self.steps
        x = z
        cc = self.cond(c)
        # deterministic DDIM-like subsequence for speed while retaining the learned model
        ts = torch.linspace(self.steps - 1, 0, steps, device=x.device).long()
        for i, t in enumerate(ts):
            tt = torch.full((x.size(0),), int(t), device=x.device, dtype=torch.float32) / self.steps
            eps = self.net(x, cc, tt)
            a = self.abar[t]
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-10, 10)
            if i + 1 < len(ts):
                tn = ts[i + 1]
                an = self.abar[tn]
                x = an.sqrt() * x0 + (1 - an).sqrt() * eps
            else:
                x = x0
        return x


class ConditionalDDPMv2(ConditionalDDPM):
    """G5-v2: cosine schedule from adjacent abar ratios."""
    def __init__(self, cond_kind="mlp", cond_dim=768, steps=500):
        nn.Module.__init__(self)
        self.cond = ConditionInterface(cond_kind, cond_dim)
        self.steps = steps
        self.net = TokenBlock(cond_dim=self.cond.out_dim, time_token=True)
        t = torch.linspace(0, steps, steps + 1) / steps
        abar = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        abar = abar / abar[0]
        betas = (1 - abar[1:] / abar[:-1]).clamp(1e-4, 0.999)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1 - betas)
        self.register_buffer("abar", torch.cumprod(1 - betas, 0).clamp(min=1e-4))


class ConditionalFlow(nn.Module):
    """G6: conditional flow matching, Euler ODE sampling."""

    def __init__(self, cond_kind="mlp", cond_dim=768):
        super().__init__()
        self.cond = ConditionInterface(cond_kind, cond_dim)
        self.net = TokenBlock(cond_dim=self.cond.out_dim, time_token=True)

    def forward(self, x1, c):
        b = x1.size(0)
        x0 = torch.randn_like(x1)
        t = torch.rand(b, device=x1.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        target = x1 - x0
        pred = self.net(xt, self.cond(c), t)
        return F.mse_loss(pred, target)

    @torch.no_grad()
    def sample(self, z, c, steps=50):
        x = z
        cc = self.cond(c)
        for i in range(steps):
            t = torch.full((x.size(0),), i / steps, device=x.device)
            v = self.net(x, cc, t)
            x = x + v / steps
        return x


class Critic(nn.Module):
    """Unsupervised critic D(x); LayerNorm, no BatchNorm (gradient penalty safe)."""

    def __init__(self, in_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.LayerNorm(512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, True), nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.net(x)


class SupervisedCritic(nn.Module):
    """SD([x || cond]); cond is the same representation the generator receives."""

    def __init__(self, cond_dim):
        super().__init__()
        d = 512 + cond_dim
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.LayerNorm(512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, True), nn.Linear(256, 1),
        )

    def forward(self, x, c):
        return self.net(torch.cat([x, c], 1))


class OriginalCritic(nn.Module):
    """Public PAMol discriminator forward graph, with optional raw 768-D condition."""

    def __init__(self, conditional=False):
        super().__init__()
        self.condition = nn.Linear(768, 512) if conditional else None
        self.net = nn.Sequential(
            nn.Linear(1024 if conditional else 512, 512), nn.LeakyReLU(0.2, True),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, True), nn.Linear(256, 1),
        )

    def forward(self, x, c=None):
        if self.condition is not None:
            x = torch.cat((x, self.condition(c.float())), dim=1)
        return self.net(x)


def make_generator(name, cond_kind="mlp"):
    if name == "g0":
        return OriginalGenerator()
    if name == "g1deep":
        return ExtendedMLPGenerator(cond_kind)
    if name == "g1":
        return DeepMLPGenerator(cond_kind)
    if name == "g2":
        return ResMLPGenerator(cond_kind)
    if name == "g3":
        return TransformerGenerator(cond_kind)
    if name == "g4":
        return ConditionalVAE(cond_kind)
    if name == "g5":
        return ConditionalDDPM(cond_kind)
    if name == "g5v2":
        return ConditionalDDPMv2(cond_kind)
    if name == "g6":
        return ConditionalFlow(cond_kind)
    raise KeyError(name)



"""Frozen official MLP, projected velocity model, behavior policy, and EMA."""
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

HOLD = 4
N_OPTIONS = 5


def generator_body():
    # The second positional argument of official BatchNorm1d(256, 0.8) is eps.
    return nn.Sequential(nn.Linear(1024, 512), nn.LeakyReLU(0.2), nn.Linear(512, 256),
                         nn.BatchNorm1d(256, eps=0.8), nn.LeakyReLU(0.2), nn.Linear(256, 512))


def load_generator(path, device):
    ck = torch.load(path, map_location='cpu')
    if int(ck['latent_dim']) != 512 or math.prod(ck['data_shape']) != 512:
        raise ValueError(f'Unexpected official Generator dimensions in {path}')
    g = generator_body()
    g.load_state_dict(ck['model'], strict=True)
    return g.to(device).eval().requires_grad_(False)


class PCAState(nn.Module):
    def __init__(self, pca, floor):
        super().__init__()
        for name in ('mean', 'components', 'explained_variance'):
            self.register_buffer(name, torch.as_tensor(pca[name], dtype=torch.float32))
        self.register_buffer('scale', self.explained_variance.clamp_min(0).sqrt().clamp_min(floor))

    def project(self, h):
        return (h - self.mean) @ self.components.T

    def update(self, h0, x0, xt):
        return h0 + (xt - x0) @ self.components


class Sinusoidal(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('frequency', (2 * math.pi) * torch.exp(torch.linspace(0, -8, 32)))

    def forward(self, u):
        angle = u.reshape(-1, 1) * self.frequency
        return torch.cat((angle.sin(), angle.cos()), dim=-1)


class FilmBlock(nn.Module):
    def __init__(self, width, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(width, 2 * width)
        self.linear1 = nn.Linear(width, width)
        self.linear2 = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h, context):
        scale, bias = self.film(context).chunk(2, dim=-1)
        v = self.linear1(self.norm(h)) * (1 + scale.tanh()) + bias
        return h + self.drop(self.linear2(F.silu(v)))


class Refiner(nn.Module):
    def __init__(self, pca_dim=128, width=512, depth=3, d_r=0, dropout=0.0, residual_scale=0.05):
        super().__init__()
        pocket_hidden = max(1, width // 2)
        self.pocket = nn.Sequential(nn.Linear(768, pocket_hidden), nn.SiLU(), nn.Linear(pocket_hidden, width))
        self.option = nn.Embedding(N_OPTIONS, 64)
        self.option_proj = nn.Linear(64, width)
        self.time = nn.Sequential(Sinusoidal(), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, width))
        self.x0 = nn.Linear(pca_dim, width)
        self.state = nn.Linear(pca_dim, width)
        self.posterior = nn.Linear(d_r, width) if d_r else None
        if self.posterior is not None:
            nn.init.zeros_(self.posterior.weight)
            nn.init.zeros_(self.posterior.bias)
        self.blocks = nn.ModuleList(FilmBlock(width, dropout) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, pca_dim))
        # Start as an almost-identity refiner; the trust region keeps it close to h0.
        self.scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(self, xt, x0, fp, option, u, r=None):
        ctx = self.pocket(fp) + self.option_proj(self.option(option)) + self.time(u) + self.x0(x0)
        if r is not None:
            if self.posterior is None:
                raise ValueError('r supplied with d_r=0')
            ctx = ctx + self.posterior(r)
        h = self.state(xt) + ctx
        for block in self.blocks:
            h = block(h, ctx)
        out = self.scale * self.out(h)
        return out.masked_fill(option[:, None] == HOLD, 0)


class OptionPolicy(nn.Module):
    def __init__(self, pca_dim=128, width=256):
        super().__init__()
        # HOLD is not trained. Eval can optionally add it with an explicit prior.
        self.layers = nn.Sequential(nn.Linear(pca_dim + 768, width), nn.LayerNorm(width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU(), nn.Linear(width, HOLD))

    def forward(self, x0, fp):
        return self.layers(torch.cat((x0, fp), dim=-1))


def build_models(pca_dim, cfg):
    kw = dict(cfg)
    policy_width = kw.pop('policy_width', 256)
    return nn.ModuleDict({'refiner': Refiner(pca_dim, **kw), 'policy': OptionPolicy(pca_dim, policy_width)})


class EMA:
    def __init__(self, model, decay):
        self.model, self.decay = model, decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters()}

    @torch.no_grad()
    def update(self):
        for n, p in self.model.named_parameters():
            self.shadow[n].lerp_(p.detach(), 1 - self.decay)

    @torch.no_grad()
    def copy_to_model(self):
        for n, p in self.model.named_parameters():
            p.copy_(self.shadow[n])

    def load(self, state):
        if set(state) != set(self.shadow):
            raise ValueError('EMA keys do not match model parameters')
        self.shadow = {n: state[n].to(p).clone() for n, p in self.shadow.items()}

    @contextmanager
    def applied(self):
        saved = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        self.copy_to_model()
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in self.model.named_parameters():
                    p.copy_(saved[n])


@torch.no_grad()
def refine(refiner, pca, h0, x0, fp, option, steps, r=None):
    if steps < 0:
        raise ValueError('Euler steps must be nonnegative')
    if not steps:
        return h0
    xt = x0
    # d_r=0 refiners have no posterior branch; passing r to them raises. Callers that
    # always compute r (eval_generation) must be able to reuse this path.
    rr = r if getattr(refiner, 'posterior', None) is not None else None
    for i in range(steps):
        u = x0.new_full((len(x0),), i / steps)
        xt = xt + refiner(xt, x0, fp, option, u, r=rr) / steps
    return pca.update(h0, x0, xt)

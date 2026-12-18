"""Prior-head ablation framework for pocket-conditioned molecular latent generation.

Frozen trunk (inherited from the paper's PAMol setup):
    ligand latent x  in R^512   (ChEMBL heteroencoder, decoder is frozen and shared)
    pocket condition c in R^768 (paper: TAPE seq / our fused HGNN-MCF; both available)

Swappable prior heads (this is the ablation axis):
    flow   : rectified-flow / conditional flow matching, ODE sampling
    gauss  : conditional diagonal Gaussian (mu, logvar)
    point  : deterministic mean + fixed residual noise (degenerate prior)

Swappable condition source (second ablation axis):
    hgnn   : protein_hgnn_mcf_*  (fused condition the paper's C_Generator consumes)
    tape   : proteinbert_*       (sequence-only branch)
    none   : learned null condition (unconditional sanity floor)

Everything is scored with the SAME decoder and the SAME docking protocol, so the
comparison is "which prior over the latent space", not "which reranker".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
ROOT = Path("/root/autodl-tmp/work/fm")
D_LAT = 512
D_COND = 768

COND_FILES = {
    "hgnn": ("protein_hgnn_mcf_train.npy", "protein_hgnn_mcf_test.npy"),
    "tape": ("proteinbert_train_768.npy", "proteinbert_test_768.npy"),
    "none": (None, None),
}


# ---------------------------------------------------------------- data plumbing
def load_latents() -> np.ndarray:
    return np.load(FEAT / "ddc_chembl_train_512.npy", mmap_mode="r")


def load_cond(name: str, split: str) -> np.ndarray:
    f = COND_FILES[name][0 if split == "train" else 1]
    if f is None:
        return np.zeros((len(load_latents()) if split == "train" else 100, D_COND), np.float32)
    return np.load(FEAT / f, mmap_mode="r")


@dataclass
class Norm:
    """Per-dimension z-score; zero-variance dims are dropped to a constant 0."""
    x_mean: list
    x_std: list
    c_mean: list
    c_std: list

    @staticmethod
    def fit(x: np.ndarray, c: np.ndarray) -> "Norm":
        def stat(a):
            m = np.asarray(a.mean(0), np.float64)
            s = np.asarray(a.std(0), np.float64)
            s = np.where(s < 1e-6, 1.0, s)
            return m, s
        xm, xs = stat(x)
        cm, cs = stat(c)
        return Norm(list(xm), list(xs), list(cm), list(cs))

    def torch(self, device="cuda"):
        t = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
        return t(self.x_mean), t(self.x_std), t(self.c_mean), t(self.c_std)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=1))


def get_test_split():
    """47 test pockets in manifest order + the feature row each one maps to.

    Verified 2026-12-06: manifest[i]['tape_row'] == position of that pocket inside
    pamol_run_now/audit/staging_test.csv (100 rows), and both test feature arrays are
    aligned with that CSV, so one row index serves tape and hgnn.
    """
    man = json.loads((Path("/root/autodl-tmp/work/independent/manifest.json")).read_text())
    keys = [e["key"] for e in man]
    rows = [int(e["tape_row"]) for e in man]
    return keys, rows


# ---------------------------------------------------------------------- modules
def mlp(sizes, act=nn.SiLU, drop=0.0, out_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or out_act:
            layers += [act()]
            if drop:
                layers.append(nn.Dropout(drop))
    return nn.Sequential(*layers)


class Backbone(nn.Module):
    """Condition -> context vector. Shared by every head, so the ablation only swaps the head."""

    def __init__(self, d_cond=D_COND, d_h=1024, depth=2, drop=0.0):
        super().__init__()
        sizes = [d_cond] + [d_h] * depth + [d_h]
        self.net = mlp(sizes, drop=drop)
        self.null_cond = nn.Parameter(torch.zeros(d_cond))
        self.norm = nn.LayerNorm(d_h)

    def forward(self, c):
        return self.norm(self.net(c))


class TimeEmb(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.net = mlp([1, d, d], out_act=True)

    def forward(self, t):
        return self.net(t.view(-1, 1))


class FlowHead(nn.Module):
    """v_theta(x_t, t, h) with FiLM time modulation; sample by Euler integration."""

    name = "flow"

    def __init__(self, d_h=1024, d_x=D_LAT, d_t=64, width=1024):
        super().__init__()
        self.d_x = d_x
        self.temb = TimeEmb(d_t)
        self.film = nn.Linear(d_t, 2 * width)
        self.inp = nn.Linear(d_x + d_h, width)
        self.blk = mlp([width, width, width], drop=0.0)
        self.out = nn.Linear(width, d_x)

    def forward(self, x, t, h):
        te = self.temb(t)
        scale, shift = self.film(te).chunk(2, -1)
        u = self.inp(torch.cat([x, h], -1))
        u = self.blk(u) * (1 + scale) + shift
        return self.out(u)

    @torch.no_grad()
    def sample(self, h, n, steps=50, cfg_scale=1.0, null_h=None, seed=None):
        g = torch.Generator(device=h.device)
        if seed is not None:
            g.manual_seed(int(seed))
        B = h.shape[0]
        hh = h.unsqueeze(1).expand(B, n, h.shape[-1]).reshape(B * n, -1)
        x = torch.randn(B * n, self.d_x, device=h.device, generator=g)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B * n,), i * dt, device=h.device)
            v = self(x, t, hh)
            if cfg_scale != 1.0 and null_h is not None:
                nh = null_h.unsqueeze(0).expand(B * n, -1)
                v = v + cfg_scale * (v - self(x, t, nh))
            x = x + dt * v
        return x.view(B, n, self.d_x)


class GaussHead(nn.Module):
    name = "gauss"

    def __init__(self, d_h=1024, d_x=D_LAT, width=1024):
        super().__init__()
        self.d_x = d_x
        self.net = mlp([d_h, width, width, 2 * d_x])

    def forward(self, h):
        o = self.net(h)
        mu, logv = o.chunk(2, -1)
        return mu, logv.clamp(-10, 4)

    def loss(self, h, x):
        mu, logv = self(h)
        return 0.5 * (logv + (x - mu) ** 2 / logv.exp()).mean()

    @torch.no_grad()
    def sample(self, h, n, **_):
        mu, logv = self(h)
        eps = torch.randn(h.shape[0], n, self.d_x, device=h.device)
        return mu.unsqueeze(1) + (0.5 * logv).exp().unsqueeze(1) * eps


class PointHead(nn.Module):
    """Deterministic conditional mean + one fixed noise level (degenerate prior, lower bound).

    The noise level is not learned jointly: a Gaussian NLL would drive it to zero and blow up,
    so training is plain MSE and `log_sigma` is set once from the residual std.
    """

    name = "point"

    def __init__(self, d_h=1024, d_x=D_LAT, width=1024):
        super().__init__()
        self.d_x = d_x
        self.net = mlp([d_h, width, width, d_x])
        self.log_sigma = nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def forward(self, h):
        return self.net(h)

    def loss(self, h, x):
        return F.mse_loss(self(h), x)

    def calibrate(self, residual_mse):
        import math
        self.log_sigma.data.fill_(0.5 * math.log(max(residual_mse, 1e-6)))

    @torch.no_grad()
    def sample(self, h, n, **_):
        mu = self(h)
        s = self.log_sigma.exp()
        eps = torch.randn(h.shape[0], n, self.d_x, device=h.device)
        return mu.unsqueeze(1) + s * eps




# ------------------------------------------------------------------------ train
class EMA:
    """Exponential moving average over several modules; keys are '<prefix>.<param>'."""

    def __init__(self, modules: dict, decay=0.999):
        self.modules = modules
        self.decay = decay
        self.shadow = {}
        for pfx, m in modules.items():
            for k, v in m.state_dict().items():
                if v.dtype.is_floating_point:
                    self.shadow[f"{pfx}.{k}"] = v.detach().clone().float()

    @torch.no_grad()
    def update(self):
        for pfx, m in self.modules.items():
            for k, v in m.state_dict().items():
                key = f"{pfx}.{k}"
                if key in self.shadow:
                    self.shadow[key].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    @torch.no_grad()
    def copy_to(self):
        for pfx, m in self.modules.items():
            sd = m.state_dict()
            for k in list(sd):
                key = f"{pfx}.{k}"
                if key in self.shadow:
                    sd[k].copy_(self.shadow[key])
            m.load_state_dict(sd)


def load_ema(ckpt: dict, backbone, head, device="cuda"):
    """Restore EMA weights into fresh modules (used by sample.py)."""
    shadow = ckpt.get("ema") or {}
    for pfx, m in (("backbone", backbone), ("head", head)):
        sd = m.state_dict()
        for k, v in sd.items():
            key = f"{pfx}.{k}"
            if key in shadow:
                v.copy_(shadow[key].to(v.device, v.dtype))
        m.load_state_dict(sd)
    return backbone.to(device), head.to(device)


def _ot_pair(x0, x1):
    """Minibatch optimal-transport pairing (squared L2). Returns x0 permuted to match x1."""
    from scipy.optimize import linear_sum_assignment
    c = torch.cdist(x1, x0) ** 2
    r, cc = linear_sum_assignment(c.detach().cpu().numpy())
    perm = torch.as_tensor(cc, device=x0.device)
    return x0[perm]


def cfm_loss(head, h, x, t, ot=False, ot_chunk=256):
    """Rectified-flow target: velocity of the linear path N(0,I) -> data.

    With ``ot`` the noise is matched to the data by minibatch optimal transport, which
    straightens the paths and stops the field from averaging distinct modes into the voids
    between them (the failure mode measured on 2026-12-07: samples decoded to HA~12
    where noise-matched real latents of the same NN distance decode to HA~23).
    """
    x0 = torch.randn_like(x)
    if ot:
        parts0, parts1 = [], []
        for i in range(0, len(x), ot_chunk):
            parts0.append(_ot_pair(x0[i:i + ot_chunk], x[i:i + ot_chunk]))
            parts1.append(x[i:i + ot_chunk])
        x0, x = torch.cat(parts0), torch.cat(parts1)
    xt = (1 - t)[:, None] * x0 + t[:, None] * x
    return F.mse_loss(head(xt, t, h), x - x0)



class SinEmb(nn.Module):
    """Fourier features for the flow time variable (scalar t in [0,1])."""

    def __init__(self, dim=128):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, 8, dim // 2) * (-1.0)))

    def forward(self, t):
        a = t.view(-1, 1) * self.freq * 2 * 3.141592653589793
        return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    """Pre-norm residual block with FiLM modulation from the (condition + time) vector."""

    def __init__(self, w):
        super().__init__()
        self.norm = nn.LayerNorm(w, elementwise_affine=False)
        self.l1 = nn.Linear(w, w)
        self.l2 = nn.Linear(w, w)
        self.film = nn.Linear(w, 2 * w)
        nn.init.zeros_(self.film.weight)   # start as identity, grow modulation only if useful
        nn.init.zeros_(self.film.bias)

    def forward(self, u, c):
        scale, shift = self.film(c).chunk(2, -1)
        # tanh keeps the gain in (0, 2); unbounded gains are what made the 40k run diverge
        v = self.l1(self.norm(u)) * (1 + torch.tanh(scale)) + shift
        return u + self.l2(F.silu(v))


class FlowResHead(nn.Module):
    """Residual flow-matching field; same interface as FlowHead but deeper conditioning.

    The MLP head only sees the pocket through one input concat plus one FiLM layer.
    Here every residual block is modulated by (condition + time), which is what lets the
    field actually vary with the pocket instead of collapsing to the marginal.
    """

    name = "flowres"

    def __init__(self, d_h=1024, d_x=D_LAT, d_t=128, width=1024, depth=4):
        super().__init__()
        self.d_x = d_x
        self.temb = nn.Sequential(SinEmb(d_t), nn.Linear(d_t, width), nn.SiLU())
        self.cond = nn.Linear(d_h, width)
        self.inp = nn.Linear(d_x, width)
        self.blocks = nn.ModuleList([ResBlock(width) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, d_x)

    def forward(self, x, t, h):
        c = self.cond(h) + self.temb(t)
        u = self.inp(x) + c
        for b in self.blocks:
            u = b(u, c)
        return self.out(self.out_norm(u))

    @torch.no_grad()
    def sample(self, h, n, steps=50, cfg_scale=1.0, null_h=None, seed=None):
        g = torch.Generator(device=h.device)
        if seed is not None:
            g.manual_seed(int(seed))
        B = h.shape[0]
        hh = h.unsqueeze(1).expand(B, n, h.shape[-1]).reshape(B * n, -1)
        x = torch.randn(B * n, self.d_x, device=h.device, generator=g)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((B * n,), i * dt, device=h.device)
            v = self(x, t, hh)
            if cfg_scale != 1.0 and null_h is not None:
                nh = null_h.unsqueeze(0).expand(B * n, -1)
                v = v + cfg_scale * (v - self(x, t, nh))
            x = x + dt * v
        return x.view(B, n, self.d_x)






class SizeEmb(nn.Module):
    """Fourier embedding of the ligand heavy-atom count, added to the pocket context.

    Without this the prior can only learn the *marginal* size for a pocket. Measured on
    2026-12-07: the 47 test reference ligands are much smaller (HA 16) than the training
    average (HA 24) and Vina tracks size with r = -0.78, so size has to be an input the
    sampler can set, not something the model has to guess.
    """

    def __init__(self, d_h=1024, n_freq=32, scale=60.0):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, 6, n_freq // 2) * -1.0)
                             * (2 * 3.141592653589793))
        self.proj = nn.Sequential(nn.Linear(n_freq, d_h), nn.SiLU(), nn.Linear(d_h, d_h))
        self.scale = scale

    def forward(self, ha):
        x = (ha.float() / self.scale).view(-1, 1)
        a = x * self.freq.view(1, -1)
        return self.proj(torch.cat([a.sin(), a.cos()], -1))

HEADS = {c.name: c for c in (FlowHead, FlowResHead, GaussHead, PointHead)}


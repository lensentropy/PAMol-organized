"""Paper-faithful PAMol components trained from scratch: hypergraph HGNN + MCF fusion + WGAN-GP.

Structure follows IJCAI'25 sec 2.1-2.5:
  hypergraph conv (eq 3):  P' = sigma( Dv^-1/2 H We^-1 H^T Dv^-1/2 P Theta )
  2 conv layers + mean pooling  -> Ph (768)
  MCF (eq 4-9):
     h = W_h Ph, s = W_s Ps                     (768 -> 512)
     Ci = h_i (outer) s_i                       (512x512)
     Flocal  = ReLU(Pool(Conv(Ci)))
     Fglobal = Linear(flatten(Ci))
     Flg = MLP([Flocal, Fglobal])
     Fsc = MLP(h * s)
     Fp  = MLP([Flg, Fsc])                      (512)
  CMG: Mf = G([z, Fp]);  D(Fm)/D(Mf);  SD([Fm,Fp])/SD([Mf,Fp]);  WGAN-GP
Inputs are the real paper features: TAPE ProteinBERT 768-d sequence embeddings + pocket hypergraphs.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
OUT = W / "gan_paper"
OUT.mkdir(parents=True, exist_ok=True)


class HGNN(nn.Module):
    def __init__(self, in_dim=34, hidden=64, out_dim=768, layers=2):
        super().__init__()
        dims = [in_dim, hidden, out_dim][: layers + 1]
        self.theta = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

    def forward(self, x, g, mask):
        # x: (B, N, F), g: (B, N, N) incidence, mask: (B, N) bool
        dv = g.sum(2).clamp(min=1e-6)          # (B,N)
        de = g.sum(1).clamp(min=1e-6)          # (B,N)
        dvi = dv.pow(-0.5)
        dei = de.pow(-1)
        # (B,N,N) = diag(dvi) @ g @ diag(dei) @ g^T @ diag(dvi)
        A = torch.einsum("bi,bij,bj,bkj,bk->bik", dvi, g, dei, g, dvi)
        h = x
        for i, lin in enumerate(self.theta):
            h = A @ h
            h = lin(h)
            if i < len(self.theta) - 1:
                h = torch.relu(h)
        h = h * mask.unsqueeze(-1)
        return h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1.0)   # (B,768)


class MCF(nn.Module):
    def __init__(self, d=768, proj=512):
        super().__init__()
        self.wh = nn.Linear(d, proj)
        self.ws = nn.Linear(d, proj)
        self.conv1 = nn.Sequential(nn.Conv2d(1, 8, 5), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(8, 8, 5), nn.BatchNorm2d(8), nn.MaxPool2d(2), nn.ReLU())
        side = (proj - 4) // 2 - 4
        side = (side) // 2
        self.fc_local = nn.Linear(8 * side * side, proj)
        self.fc_global = nn.Linear(proj * proj, proj)
        self.mlp_lg = nn.Sequential(nn.Linear(2 * proj, proj), nn.ReLU(), nn.Linear(proj, proj))
        self.mlp_sc = nn.Sequential(nn.Linear(proj, proj), nn.ReLU(), nn.Linear(proj, proj))
        self.out = nn.Sequential(nn.Linear(2 * proj, proj), nn.ReLU(), nn.Linear(proj, proj))

    def forward(self, ph, ps):
        h = self.wh(ph)
        s = self.ws(ps)
        c = h.unsqueeze(2) * s.unsqueeze(1)                 # (B,512,512)
        z = c.unsqueeze(1)
        z = self.conv2(self.conv1(z)).flatten(1)
        flocal = F.relu(self.fc_local(z))
        fglobal = self.fc_global(c.flatten(1))
        flg = self.mlp_lg(torch.cat([flocal, fglobal], 1))
        fsc = self.mlp_sc(h * s)
        return torch.nn.functional.layer_norm(self.out(torch.cat([flg, fsc], 1)), (512,))


def block(in_f, out_f, normalize=True):
    layers = [nn.Linear(in_f, out_f)]
    if normalize:
        layers.append(nn.BatchNorm1d(out_f, 0.8))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class Generator(nn.Module):
    """Residual generator: base(cond) reproduces the pocket's typical ligand, z only perturbs it.

    Diagnostics on the plain `MLP([z, cond])` generator showed the random z dominating the output
    direction (cosine to the nearest real latent stayed at 0.09 even after scale matching and a
    z=0 reconstruction anchor). Splitting the network into a condition-only base plus a small
    residual makes the generated manifold stay near the real one while z still supplies diversity.
    """

    def __init__(self, out_dim=512):
        super().__init__()
        self.base = nn.Sequential(*block(512, 256), nn.Linear(256, out_dim))
        self.res = nn.Sequential(*block(1024, 512, normalize=False), *block(512, 256),
                                 nn.Linear(256, out_dim))
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)
        self.res_scale = nn.Parameter(torch.tensor(0.15))
        self.scale = nn.Parameter(torch.tensor(25.0))

    def forward(self, z, cond):
        out = self.base(cond) + self.res_scale * self.res(torch.cat([z, cond], 1))
        return out * self.scale


class Critic(nn.Module):
    """WGAN critic with spectral normalisation on every layer: without it the unconstrained
    linear critic lets both the gradient penalty and the generator explode."""

    def __init__(self, in_dim=512):
        super().__init__()

        def sn_linear(i, o):
            return nn.utils.parametrizations.spectral_norm(nn.Linear(i, o))

        self.model = nn.Sequential(sn_linear(in_dim, 512), nn.LeakyReLU(0.2, True),
                                   sn_linear(512, 256), nn.LeakyReLU(0.2, True),
                                   sn_linear(256, 1))

    def forward(self, x):
        return self.model(x)


def gradient_penalty(critic, real, fake, device):
    a = torch.rand(real.size(0), 1, device=device)
    interp = (a * real + (1 - a) * fake).requires_grad_(True)
    score = critic(interp)
    g = torch.autograd.grad(score, interp, torch.ones_like(score), create_graph=True)[0]
    return ((g.norm(2, dim=1) - 1) ** 2).mean()


_CACHE = None


def _graph_cache():
    """packed hypergraph arrays (built by build_graph_cache.py); indexed by official row index"""
    global _CACHE
    if _CACHE is None:
        d = Path("/root/autodl-tmp/work/dev_split/graph_cache")
        if not (d / "meta.json").exists():
            _CACHE = False
        else:
            _CACHE = (np.load(d / "x_cache.npy", mmap_mode="r"),
                      np.load(d / "g_cache.npy", mmap_mode="r"),
                      np.load(d / "len_cache.npy"))
    return _CACHE


def load_batch(rows, feat_row, tape, gdir, lig, device):
    cache = _graph_cache()
    xs, gs, ms, ps, ys = [], [], [], [], []
    for r, fi in rows:
        if cache:
            xc, gc, lc = cache
            k = int(lc[r])
            xs.append(torch.from_numpy(np.asarray(xc[r, :k], dtype=np.float32)))
            gs.append(torch.from_numpy(np.asarray(gc[r, :k, :k], dtype=np.float32)))
        else:
            d = np.load(gdir / f"{int(fi):06d}.npz")
            xs.append(torch.from_numpy(d["x"].astype(np.float32)))
            gs.append(torch.from_numpy(d["g"].astype(np.float32)))
        ps.append(torch.from_numpy(np.asarray(tape[fi], dtype=np.float32)))
        ys.append(torch.from_numpy(np.asarray(lig[r], dtype=np.float32)))
    n = max(x.size(0) for x in xs)
    B = len(xs)
    X = torch.zeros(B, n, 34)
    G = torch.zeros(B, n, n)
    M = torch.zeros(B, n, dtype=torch.bool)
    for i, (x, g) in enumerate(zip(xs, gs)):
        k = x.size(0)
        X[i, :k] = x
        G[i, :k, :k] = g
        M[i, :k] = True
    return X.to(device), G.to(device), M.to(device), \
        torch.stack(ps).to(device), torch.stack(ys).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d-lr", type=float, default=2e-4)
    ap.add_argument("--n-critic", type=int, default=5)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--tag", default="paper")
    ap.add_argument("--limit", type=int, default=0, help="use only N rows (smoke test)")
    ap.add_argument("--rows-per-epoch", type=int, default=0,
                    help="subsample this many rows per epoch (0 = all); a step costs ~0.034 s at "
                         "batch 16, so 600 steps/epoch keeps an epoch at ~20 s")
    args = ap.parse_args()

    import copy
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    ad = np.load(W / "adapter_data/train.npz")
    feat_row = ad["feat_row"]
    tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
    lig = np.load(W / "official_space/train_latents.npy", mmap_mode="r").reshape(-1, 512)
    gdir = FEAT / "hgnn_graphs/train"

    n = len(feat_row)
    idx = np.arange(n)
    if args.limit:
        idx = idx[: args.limit]
    rows = [(int(r), int(feat_row[r])) for r in idx]
    print(f"rows {len(rows)} | device {device}", flush=True)

    hgnn = HGNN().to(device)
    mcf = MCF().to(device)
    G = Generator().to(device)
    D = Critic(512).to(device)
    SD = Critic(1024).to(device)

    gen_params = list(hgnn.parameters()) + list(mcf.parameters()) + list(G.parameters())
    optG = torch.optim.Adam(gen_params, lr=args.lr, betas=(0.5, 0.9))
    optD = torch.optim.Adam(list(D.parameters()) + list(SD.parameters()), lr=args.d_lr, betas=(0.5, 0.9))
    ema = {k: copy.deepcopy(v).eval() for k, v in
           (("hgnn", hgnn), ("mcf", mcf), ("G", G))}
    for m in ema.values():
        for p_ in m.parameters():
            p_.requires_grad_(False)

    steps = len(rows) // args.batch
    if args.rows_per_epoch:
        steps = max(1, min(steps, args.rows_per_epoch // args.batch))
    print(f"steps/epoch {steps}", flush=True)
    log, t0 = [], time.time()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(rows))
        dl = gl = 0.0
        for s in range(steps):
            sel = [rows[j] for j in order[s * args.batch:(s + 1) * args.batch]]
            X, Gg, M, Ps, real = load_batch(sel, feat_row, tape, gdir, lig, device)
            ph = hgnn(X, Gg, M)
            cond = mcf(ph, Ps)
            cond_d = cond.detach()
            for _ in range(args.n_critic):
                z = torch.randn(len(sel), 512, device=device)
                fake = G(z, cond_d).detach()
                loss_d = (D(fake).mean() - D(real).mean()) + \
                         (SD(torch.cat([fake, cond_d], 1)).mean() -
                          SD(torch.cat([real, cond_d], 1)).mean()) + \
                         10.0 * (gradient_penalty(D, real, fake, device) +
                                 gradient_penalty(SD, torch.cat([real, cond_d], 1),
                                                  torch.cat([fake, cond_d], 1), device))
                optD.zero_grad(set_to_none=True)
                loss_d.backward()
                optD.step()
            z = torch.randn(len(sel), 512, device=device)
            fake = G(z, cond)
            loss_g = -D(fake).mean() - SD(torch.cat([fake, cond], 1)).mean()
            optG.zero_grad(set_to_none=True)
            loss_g.backward()
            optG.step()
            dl += float(loss_d)
            gl += float(loss_g)

        with torch.no_grad():
            for name, mod in (("hgnn", hgnn), ("mcf", mcf), ("G", G)):
                for a, b in zip(ema[name].parameters(), mod.parameters()):
                    a.mul_(args.ema).add_(b.detach(), alpha=1 - args.ema)

        if epoch % 5 == 0 or epoch == 1:
            rec = {"epoch": epoch, "d_loss": round(dl / max(steps, 1), 3),
                   "g_loss": round(gl / max(steps, 1), 3),
                   "minutes": round((time.time() - t0) / 60, 1)}
            log.append(rec)
            print(json.dumps(rec), flush=True)

        if epoch % args.ckpt_every == 0 or epoch == args.epochs:
            torch.save({"hgnn": ema["hgnn"].state_dict(), "mcf": ema["mcf"].state_dict(),
                        "G": ema["G"].state_dict(), "D": D.state_dict(), "SD": SD.state_dict(),
                        "epoch": epoch, "args": vars(args)}, OUT / f"{args.tag}_e{epoch}.pt")

    (OUT / f"{args.tag}_log.json").write_text(json.dumps(log, indent=1))
    print("done")


if __name__ == "__main__":
    main()

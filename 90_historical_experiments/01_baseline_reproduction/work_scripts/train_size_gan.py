"""Size-conditioned from-scratch PAMol: the condition carries the expected ligand size.

Motivation (from this session's diagnostics): an unconditioned GAN trained on CrossDocked collapses to
small, polar molecules (heavy atoms ~20 vs the reference ~30), which is exactly what kills binding.
The paper's MCF sees only pocket structure, so nothing forces the generated size to match the pocket.

Change (encoding, not epochs):
    Fp = Encoder([pocket_feature(768), size_signal])
      * training : size_signal = normalized TRUE ligand heavy-atom count (teacher forcing)
      * inference: size_signal = normalized size predicted from the pocket crop extent
                   (calibrated separately, Spearman 0.49 on the 47 test pockets)
Everything else (G / D / SD / WGAN-GP / data) is unchanged, so the effect is isolated.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

W = Path("/root/autodl-tmp/work")
OUT = W / "gan_size"
OUT.mkdir(parents=True, exist_ok=True)


def block(in_f, out_f, normalize=True):
    layers = [nn.Linear(in_f, out_f)]
    if normalize:
        layers.append(nn.BatchNorm1d(out_f, 0.8))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class SizeConditionEncoder(nn.Module):
    def __init__(self, in_dim=768, out_dim=512, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + 1, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, p, size):
        return self.net(torch.cat([p, size], dim=1))


class Generator(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.model = nn.Sequential(
            *block(1024, 512, normalize=False),
            *block(512, 256),
            nn.Linear(256, out_dim),
        )

    def forward(self, z, cond):
        return self.model(torch.cat([z, cond], dim=1))


class Critic(nn.Module):
    def __init__(self, in_dim=512):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, 512), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.model(x)


def gradient_penalty(critic, real, fake, device):
    alpha = torch.rand(real.size(0), 1, device=device)
    interp = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    score = critic(interp)
    grads = torch.autograd.grad(outputs=score, inputs=interp,
                                grad_outputs=torch.ones_like(score),
                                create_graph=True, retain_graph=True)[0]
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d-lr", type=float, default=2e-4)
    ap.add_argument("--n-critic", type=int, default=5)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--tag", default="size")
    args = ap.parse_args()

    import copy
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    data = np.load(W / "adapter_data/train.npz")
    pocket = data["pocket"].astype(np.float32)
    lig = np.load(W / "official_space/train_latents.npy").astype(np.float32).reshape(-1, 512)
    import csv
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    ha = np.array([(Chem.MolFromSmiles(r["smiles"]).GetNumHeavyAtoms()
                    if Chem.MolFromSmiles(r["smiles"]) else 30) for r in rows], dtype=np.float32)
    print(f"size stats: mean {ha.mean():.1f} sd {ha.std():.1f} min {ha.min():.0f} max {ha.max():.0f}",
          flush=True)

    mu_p, sd_p = pocket.mean(0), pocket.std(0) + 1e-6
    size_mu, size_sd = float(ha.mean()), float(ha.std())

    p = torch.from_numpy((pocket - mu_p) / sd_p).to(device)
    s = torch.from_numpy(((ha - size_mu) / size_sd).reshape(-1, 1)).to(device)
    x = torch.from_numpy(lig).to(device)
    n = len(p)
    print(f"data: {n} pairs | device {device}", flush=True)

    enc = SizeConditionEncoder().to(device)
    G = Generator().to(device)
    D = Critic(512).to(device)
    SD = Critic(1024).to(device)
    optG = torch.optim.Adam(list(G.parameters()) + list(enc.parameters()), lr=args.lr, betas=(0.5, 0.9))
    optD = torch.optim.Adam(list(D.parameters()) + list(SD.parameters()), lr=args.d_lr, betas=(0.5, 0.9))

    ema_G = copy.deepcopy(G).eval()
    ema_enc = copy.deepcopy(enc).eval()
    for prm in list(ema_G.parameters()) + list(ema_enc.parameters()):
        prm.requires_grad_(False)

    val_idx = torch.from_numpy(rng.choice(n, 8, replace=False)).to(device)
    log, steps = [], n // args.batch
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, device=device)
        dl = gl = 0.0
        for st in range(steps):
            idx = perm[st * args.batch:(st + 1) * args.batch]
            if len(idx) < 2:
                continue
            real, size = x[idx], s[idx]
            cond = enc(p[idx], size)
            cond_d = cond.detach()
            for _ in range(args.n_critic):
                z = torch.randn(len(idx), 512, device=device)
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
            z = torch.randn(len(idx), 512, device=device)
            fake = G(z, cond)
            loss_g = -D(fake).mean() - SD(torch.cat([fake, cond], 1)).mean()
            optG.zero_grad(set_to_none=True)
            loss_g.backward()
            optG.step()
            dl += float(loss_d)
            gl += float(loss_g)

        with torch.no_grad():
            for a, b in zip(ema_G.parameters(), G.parameters()):
                a.mul_(args.ema).add_(b.detach(), alpha=1 - args.ema)
            for a, b in zip(ema_enc.parameters(), enc.parameters()):
                a.mul_(args.ema).add_(b.detach(), alpha=1 - args.ema)

        if epoch % 10 == 0 or epoch == 1:
            with torch.no_grad():
                cv = ema_enc(p[val_idx], s[val_idx])
                outs = []
                for i in range(cv.size(0)):
                    z = torch.randn(32, 512, device=device)
                    outs.append(ema_G(z, cv[i:i + 1].repeat(32, 1)))
                gv = torch.cat(outs)
                gn = gv / (gv.norm(dim=1, keepdim=True) + 1e-9)
            rec = {"epoch": epoch, "d_loss": round(dl / steps, 3), "g_loss": round(gl / steps, 3),
                   "fake_norm": round(float(gv.norm(dim=1).mean()), 2),
                   "real_norm": round(float(x[val_idx].norm(dim=1).mean()), 2),
                   "pair_cos": round(float((gn @ gn.t()).fill_diagonal_(0).mean()), 3),
                   "minutes": round((time.time() - t0) / 60, 1)}
            log.append(rec)
            print(json.dumps(rec), flush=True)

        if epoch % args.ckpt_every == 0 or epoch == args.epochs:
            torch.save({"enc": ema_enc.state_dict(), "G": ema_G.state_dict(),
                        "D": D.state_dict(), "SD": SD.state_dict(),
                        "mu_p": mu_p, "sd_p": sd_p, "size_mu": size_mu, "size_sd": size_sd,
                        "epoch": epoch, "args": vars(args)}, OUT / f"{args.tag}_e{epoch}.pt")

    torch.save({"enc": ema_enc.state_dict(), "G": ema_G.state_dict(), "D": D.state_dict(),
                "SD": SD.state_dict(), "mu_p": mu_p, "sd_p": sd_p,
                "size_mu": size_mu, "size_sd": size_sd,
                "epoch": args.epochs, "args": vars(args)}, OUT / f"{args.tag}_final.pt")
    (OUT / f"{args.tag}_log.json").write_text(json.dumps(log, indent=1))
    print("saved", OUT / f"{args.tag}_final.pt")


if __name__ == "__main__":
    main()

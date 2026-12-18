"""Train the missing PAMol components from scratch on the official data.

Paper's CMG module (IJCAI'25 sec 2.4-2.5):
    Fp   = MCF(pocket)                      768 -> 512 condition  (this is what was never released)
    Mf   = G([z, Fp])                       z ~ N(0,1)^512, Mf = DDC ligand latent
    D(Fm) vs D(Mf)                          unsupervised critic
    SD([Fm,Fp]) vs SD([Mf,Fp])              supervised (pocket-consistency) critic
    L_D  = -E[D(Fm)] - E[SD(Fmp)] + E[D(Mf)] + E[SD(Ffp)] + lambda_gp * GP

Data: official DDC latents for 53,268 (pocket, ligand) pairs + the 768-d pocket features.
Replaces only the weights the authors never published; the DDC decoder and the evaluation are unchanged.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

W = Path("/root/autodl-tmp/work")
OUT = W / "gan_scratch"
OUT.mkdir(parents=True, exist_ok=True)


def block(in_f, out_f, normalize=True):
    layers = [nn.Linear(in_f, out_f)]
    if normalize:
        layers.append(nn.BatchNorm1d(out_f, 0.8))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class ConditionEncoder(nn.Module):
    """MCF replacement: 768-d pocket feature -> 512-d condition."""

    def __init__(self, in_dim=768, out_dim=512, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, p):
        return self.net(p)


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
    """unconditional (in 512) or conditional (in 1024) critic"""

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


def gen_probe(G, cond, device, rng):
    """sample fixed-size batch per held-out pocket for collapse monitoring"""
    outs = []
    with torch.no_grad():
        for i in range(cond.size(0)):
            z = torch.randn(32, 512, device=device)
            outs.append(G(z, cond[i:i + 1].repeat(32, 1)))
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d-lr", type=float, default=0.0, help="critic lr (0 = same as --lr)")
    ap.add_argument("--lambda-gp", type=float, default=10.0)
    ap.add_argument("--n-critic", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--init", default="", help="checkpoint to warm-start from")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay for G/enc (0 = off)")
    ap.add_argument("--lr-decay", action="store_true", help="cosine decay of both lrs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    data = np.load(W / "adapter_data/train.npz")
    pocket = data["pocket"].astype(np.float32)
    lig = np.load(W / "official_space/train_latents.npy").astype(np.float32).reshape(-1, 512)
    assert len(pocket) == len(lig), (pocket.shape, lig.shape)

    mu, sd = pocket.mean(0), pocket.std(0) + 1e-6
    p = torch.from_numpy((pocket - mu) / sd).to(device)
    x = torch.from_numpy(lig).to(device)
    n = len(p)
    print(f"data: {n} pairs | pocket {tuple(p.shape)} | ligand {tuple(x.shape)} | device {device}",
          flush=True)

    enc = ConditionEncoder().to(device)
    G = Generator().to(device)
    D = Critic(512).to(device)
    SD = Critic(1024).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu")
        enc.load_state_dict(ck["enc"])
        G.load_state_dict(ck["G"])
        if "D" in ck:
            D.load_state_dict(ck["D"])
        if "SD" in ck:
            SD.load_state_dict(ck["SD"])
        print(f"warm start from {args.init} (epoch {ck.get('epoch')})", flush=True)

    optG = torch.optim.Adam(list(G.parameters()) + list(enc.parameters()), lr=args.lr, betas=(0.5, 0.9))
    optD = torch.optim.Adam(list(D.parameters()) + list(SD.parameters()),
                            lr=(args.d_lr or args.lr), betas=(0.5, 0.9))

    # held-out pocket subset for collapse monitoring
    val_idx = torch.from_numpy(rng.choice(n, 8, replace=False)).to(device)
    real_norm = float(x[val_idx].norm(dim=1).mean())

    log = []
    steps_per_epoch = n // args.batch
    t0 = time.time()

    # exponential moving average of the generator + encoder (stabilises WGAN-GP)
    import copy
    ema_G = copy.deepcopy(G).eval() if args.ema > 0 else None
    ema_enc = copy.deepcopy(enc).eval() if args.ema > 0 else None
    for p_ in (ema_G.parameters() if ema_G else []):
        p_.requires_grad_(False)
    for p_ in (ema_enc.parameters() if ema_enc else []):
        p_.requires_grad_(False)

    schedG = torch.optim.lr_scheduler.CosineAnnealingLR(optG, T_max=args.epochs) if args.lr_decay else None
    schedD = torch.optim.lr_scheduler.CosineAnnealingLR(optD, T_max=args.epochs) if args.lr_decay else None

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n, device=device)
        d_loss_acc = g_loss_acc = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * args.batch:(s + 1) * args.batch]
            if len(idx) < 2:
                continue
            real = x[idx]
            cond = enc(p[idx])
            z = torch.randn(len(idx), 512, device=device)
            fake = G(z, cond).detach()

            # ---- critics ----
            # the condition must be detached here: otherwise the critic's gradient penalty also
            # backprops into the encoder, and the second critic step reuses a freed graph
            cond_d = cond.detach()
            for _ in range(args.n_critic):
                z2 = torch.randn(len(idx), 512, device=device)
                fake2 = G(z2, cond_d).detach()
                d_real = D(real).mean()
                d_fake = D(fake2).mean()
                sd_real = SD(torch.cat([real, cond_d], 1)).mean()
                sd_fake = SD(torch.cat([fake2, cond_d], 1)).mean()
                gp1 = gradient_penalty(D, real, fake2, device)
                gp2 = gradient_penalty(SD, torch.cat([real, cond_d], 1),
                                       torch.cat([fake2, cond_d], 1), device)
                loss_d = (d_fake - d_real) + (sd_fake - sd_real) + \
                         args.lambda_gp * (gp1 + gp2)
                optD.zero_grad(set_to_none=True)
                loss_d.backward()
                optD.step()

            # ---- generator + condition encoder ----
            z3 = torch.randn(len(idx), 512, device=device)
            fake3 = G(z3, cond)
            loss_g = -D(fake3).mean() - SD(torch.cat([fake3, cond], 1)).mean()
            optG.zero_grad(set_to_none=True)
            loss_g.backward()
            optG.step()

            d_loss_acc += float(loss_d)
            g_loss_acc += float(loss_g)

        if args.ema > 0:
            d_ = args.ema
            with torch.no_grad():
                for a, b in zip(ema_G.parameters(), G.parameters()):
                    a.mul_(d_).add_(b.detach(), alpha=1 - d_)
                for a, b in zip(ema_enc.parameters(), enc.parameters()):
                    a.mul_(d_).add_(b.detach(), alpha=1 - d_)
        if schedG is not None:
            schedG.step()
            schedD.step()

        if epoch % 5 == 0 or epoch == 1:
            with torch.no_grad():
                cv = enc(p[val_idx])
                gv = gen_probe(G, cv, device, rng)
                fake_norm = float(gv.norm(dim=1).mean())
                gn = gv / (gv.norm(dim=1, keepdim=True) + 1e-9)
                pair_cos = float((gn @ gn.t()).fill_diagonal_(0).mean())
            rec = {"epoch": epoch, "d_loss": round(d_loss_acc / steps_per_epoch, 4),
                   "g_loss": round(g_loss_acc / steps_per_epoch, 4),
                   "fake_norm": round(fake_norm, 2), "real_norm": round(real_norm, 2),
                   "pair_cos": round(pair_cos, 3),
                   "minutes": round((time.time() - t0) / 60, 1)}
            log.append(rec)
            print(json.dumps(rec), flush=True)

        if epoch % args.ckpt_every == 0 or epoch == args.epochs:
            payload = {"enc": (ema_enc or enc).state_dict(), "G": (ema_G or G).state_dict(),
                       "D": D.state_dict(), "SD": SD.state_dict(), "mu": mu, "sd": sd,
                       "epoch": epoch, "args": vars(args), "ema": args.ema}
            torch.save(payload, OUT / f"{args.tag}_e{epoch}.pt")

    payload = {"enc": (ema_enc or enc).state_dict(), "G": (ema_G or G).state_dict(),
               "D": D.state_dict(), "SD": SD.state_dict(), "mu": mu, "sd": sd,
               "epoch": args.epochs, "args": vars(args), "ema": args.ema}
    torch.save(payload, OUT / f"{args.tag}_final.pt")
    (OUT / f"{args.tag}_log.json").write_text(json.dumps(log, indent=1))
    print("saved", OUT / f"{args.tag}_final.pt")


if __name__ == "__main__":
    main()

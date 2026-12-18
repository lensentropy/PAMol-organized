"""R1: learn the missing pocket -> condition(512) map against the FROZEN released components.

What is frozen: the conditional generator core (G.model, input 1024 = z(512) || c(512)), the
unsupervised critic D, and the conditional critic D_c (concat MLP, input 1024). What is trained:
E: pocket_features(768) -> c(512). Losses:
    L_fake   = -( D(G(z,c)) + D_c([G(z,c), c]) )      # fakes must convince both critics
    L_anchor = -D_c([Fm_real, c])                     # c must explain the *real* ligand of that pocket
    L_div    = hinge on pairwise cosine of c in batch  # keep conditions from collapsing to one point
The anchor term is what makes c pocket-specific rather than a universal "make-anything-real" vector.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402
from models.Discriminator import Discriminator  # noqa: E402

CK = f"{REPO}/storage/cross_dock/mol_cross"
DATA = Path("/root/autodl-tmp/work/adapter_data")
OUT = Path("/root/autodl-tmp/work/adapter_run")


class Adapter(nn.Module):
    def __init__(self, in_dim=768, out_dim=512, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=1e-3)

    def forward(self, p):
        return self.net(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--anchor", type=float, default=1.0)
    ap.add_argument("--div", type=float, default=0.1)
    ap.add_argument("--radius", type=float, default=5.0,
                    help="fixed L2 norm of the emitted condition; the critic is unbounded so the "
                         "scale must be pinned instead of learned")
    ap.add_argument("--hinge", type=float, default=1.0,
                    help="hinge margin for the critic scores; beyond it there is no gradient")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)

    g = C_Generator.load(f"{CK}/2000_generator.pth").to(device).eval()
    # NB: the checkpoints record data_shape=(1,512) even for the conditional critic, whose first
    # layer actually takes 1024 inputs (concat of ligand 512 + condition 512). Build by hand.
    d = Discriminator((1, 512))
    d.model.load_state_dict(torch.load(f"{CK}/discriminator.pth", map_location="cpu")["model"])
    d = d.to(device).eval()
    dc = Discriminator((1, 1024))
    dc.model.load_state_dict(torch.load(f"{CK}/c_discriminator.pth", map_location="cpu")["model"])
    dc = dc.to(device).eval()
    for module in (g, d, dc):
        for p in module.parameters():
            p.requires_grad_(False)

    data = np.load(DATA / "train.npz")
    pocket = data["pocket"].astype(np.float32)
    ligand = data["ligand"].astype(np.float32)
    mu = pocket.mean(0)
    sd = pocket.std(0) + 1e-6
    pocket = (pocket - mu) / sd
    np.savez(out / "pocket_norm.npz", mu=mu, sd=sd)
    print(f"data {pocket.shape} ligand {ligand.shape} | standardized pocket norm "
          f"{np.linalg.norm(pocket, axis=1).mean():.2f}", flush=True)

    pocket_t = torch.from_numpy(pocket)
    ligand_t = torch.from_numpy(ligand).reshape(len(ligand), -1)
    pocket_t = pocket_t.to(device)
    ligand_t = ligand_t.to(device)
    n = len(pocket_t)

    adapter = Adapter().to(device)
    opt = torch.optim.Adam(adapter.parameters(), lr=args.lr, betas=(0.5, 0.9))
    log = []
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch,), device=device)
        p = pocket_t[idx]
        fm = ligand_t[idx]
        z = torch.randn(args.batch, 512, device=device)
        c = args.radius * torch.nn.functional.normalize(adapter(p), dim=1)
        mf = g.model(torch.cat([z, c], dim=1))

        s_d = d(mf).mean()
        s_dc_fake = dc(torch.cat([mf, c], dim=1)).mean()
        s_dc_real = dc(torch.cat([fm, c], dim=1)).mean()
        # hinge: bounded so the frozen critic cannot be gamed by inflating the condition
        l_fake = (torch.relu(args.hinge - s_d) + torch.relu(args.hinge - s_dc_fake))
        l_anchor = torch.relu(args.hinge - s_dc_real)

        if args.div > 0:
            cn = torch.nn.functional.normalize(c, dim=1)
            sim = (cn @ cn.t()).fill_diagonal_(0).mean()
            l_div = torch.relu(sim - 0.5)
        else:
            l_div = torch.zeros((), device=device)

        loss = l_fake + args.anchor * l_anchor + args.div * l_div
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5.0)
        opt.step()

        if step % 25 == 0 or step == 1:
            rec = {"step": step, "loss": round(float(loss), 4),
                   "D_fake": round(float(s_d), 4), "Dc_fake": round(float(s_dc_fake), 4),
                   "Dc_real": round(float(s_dc_real), 4),
                   "c_norm": round(float(torch.linalg.norm(c, dim=1).mean()), 3),
                   "l_div": round(float(l_div), 4)}
            log.append(rec)
            print(json.dumps(rec), flush=True)

    torch.save({"adapter": adapter.state_dict(), "args": vars(args)},
               out / "adapter.pt")
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    print("saved", out / "adapter.pt")


if __name__ == "__main__":
    main()

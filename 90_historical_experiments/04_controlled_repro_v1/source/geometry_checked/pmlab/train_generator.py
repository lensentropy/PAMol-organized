#!/usr/bin/env python3
"""Train G1-G6 on real DDC latents conditioned on per-row E0 F_p.

G1-G3: dual critics D + SD, WGAN-GP, no spectral norm.
G4: conditional VAE, native ELBO.
G5: conditional DDPM, native noise-prediction MSE.
G6: conditional flow matching, native velocity MSE.
Condition interfaces are trained by the corresponding generation objective.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import RowData, RowDataset, collate_rows
from .models import Critic, OriginalCritic, SupervisedCritic, make_generator


def grad_norm(parameters):
    grads = [parameter.grad.detach().norm(2) for parameter in parameters
             if parameter.grad is not None]
    return torch.stack(grads).norm(2) if grads else None


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        model.load_state_dict(self.shadow)


def gradient_penalty(d, sd, real, fake, c, device):
    a = torch.rand(real.size(0), 1, device=device)
    interp = (a * real + (1 - a) * fake).requires_grad_(True)
    score = (d(interp) + sd(interp, c)) / 2
    g = torch.autograd.grad(score, interp, torch.ones_like(score), create_graph=True)[0]
    return ((g.norm(2, dim=1) - 1) ** 2).mean()


def z_dim_for(model):
    return getattr(model, "z_dim", 512)


@torch.no_grad()
def sample_model(model, z, c, steps=None):
    if hasattr(model, "sample"):
        try:
            return model.sample(z, c, steps=steps) if steps is not None else model.sample(z, c)
        except TypeError:
            return model.sample(z, c)
    return model(z, c)


@torch.no_grad()
def validate(model, rows, dev_rows, device, n_per=4, steps=None):
    model.eval()
    g = rows.group
    uniq = []
    for r in dev_rows:
        if g[r] not in uniq:
            uniq.append(int(g[r]))
    chosen = [int(next(r for r in dev_rows if g[r] == gg)) for gg in uniq[:100]]
    c = torch.from_numpy(rows.cond[chosen]).to(device).repeat_interleave(n_per, 0)
    zd = z_dim_for(model)
    z = torch.randn(c.size(0), zd, device=device, generator=torch.Generator(device=device).manual_seed(1234))
    out = sample_model(model, z, c, steps=steps)
    out = out.cpu().numpy()
    real = rows.x_z[np.asarray(chosen)]
    # pooled MMD vs real dev latents (unbiased, disjoint)
    def mmd(x, y, bw=None):
        n = min(len(x), 512); m = min(len(y), 512)
        rng = np.random.default_rng(0)
        x = x[rng.choice(len(x), n, replace=False)].astype(np.float64)
        y = y[rng.choice(len(y), m, replace=False)].astype(np.float64)
        if bw is None:
            d = ((x[:, None] - x[None]) ** 2).sum(-1)
            bw = np.median(d[np.triu_indices(n, 1)]) + 1e-6
        k = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / bw)
        return float(k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean())
    return {
        "norm_mean": float(np.linalg.norm(out, axis=1).mean()),
        "norm_ratio": float(np.linalg.norm(out, axis=1).mean() / np.linalg.norm(real, axis=1).mean()),
        "mmd2": mmd(out, real),
        "n_generated": int(len(out)),
        "n_dev_groups": len(chosen),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=["g0", "g1", "g1deep", "g2", "g3", "g4", "g5", "g5v2", "g6"])
    ap.add_argument("--cond", default="mlp", choices=["concat", "linear", "mlp"])
    ap.add_argument("--cond-source", default="e0")
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--out", default=str(Path.home() / "pamol-modlab/checkpoints"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-critic", type=int, default=5)
    ap.add_argument("--lambda-gp", type=float, default=10.0)
    ap.add_argument("--beta", type=float, default=0.1, help="VAE KL weight")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--trace-every", type=int, default=50,
                    help="Store component losses and pre-clip gradient norms every N batches (0 disables).")
    ap.add_argument("--original-critics", action="store_true", help="Use both public PAMol discriminator forward graphs.")
    args = ap.parse_args()
    if args.name == "g0" and (args.cond != "mlp" or not args.original_critics):
        ap.error("g0 has a fixed original condition block and requires --original-critics")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stem = f"gen_{args.name}_{args.cond}"
    trace_path = out / f"{stem}_trace.jsonl"
    args_path = out / f"{stem}_run.json"
    for path in (trace_path, args_path, out / f"{stem}.pt", out / f"{stem}_last.pt"):
        if path.exists():
            raise FileExistsError(f"Existing run artifact {path}. Use a fresh --out directory.")
    run_metadata = {
        "command": [sys.executable, "-m", "pmlab.train_generator", *sys.argv[1:]],
        "arguments": vars(args),
        "cwd": str(Path.cwd().resolve()),
        "data": str(Path(args.data).resolve()),
        "condition_source": args.cond_source,
        "torch_version": torch.__version__,
        "cuda": torch.version.cuda,
        "checkpoint_rule": "minimum validation MMD of the EMA model",
    }
    args_path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
    rows = RowData(args.data, args.cond_source)
    device = args.device
    train_idx = np.flatnonzero(~rows.is_dev)
    dev_idx = np.flatnonzero(rows.is_dev)
    train_ds = RowDataset(rows, train_idx)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=0, collate_fn=collate_rows)
    model = make_generator(args.name, args.cond).to(device)
    cond_dim = model.cond.out_dim
    print(json.dumps({"name": args.name, "cond": args.cond, "cond_dim": cond_dim,
                      "params": sum(p.numel() for p in model.parameters()),
                      "n_train_rows": len(train_idx), "n_dev_rows": len(dev_idx)}), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    ema = EMA(model, 0.999)
    d = sd = opt_d = opt_sd = None
    if args.name in ("g0", "g1", "g1deep", "g2", "g3"):
        d = (OriginalCritic() if args.original_critics else Critic(512)).to(device)
        sd = (OriginalCritic(conditional=True) if args.original_critics else SupervisedCritic(cond_dim)).to(device)
        opt_d = torch.optim.Adam(d.parameters(), lr=args.lr, betas=(0.5, 0.999))
        opt_sd = torch.optim.Adam(sd.parameters(), lr=args.lr, betas=(0.5, 0.999))
    critic_parameters = list(d.parameters()) if d is not None else []
    supervised_parameters = list(sd.parameters()) if sd is not None else []
    generator_parameters = list(model.parameters())
    z_dim = z_dim_for(model)
    history = []
    best = {"mmd": 1e9, "state": None, "ema": None, "epoch": -1, "val": {}}
    t0 = time.time()
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        if d is not None:
            d.train(); sd.train()
        losses = []
        components = defaultdict(list)
        for batch in loader:
            x = batch["x"].to(device); c = batch["cond"].to(device)
            b = x.size(0)
            z = torch.randn(b, z_dim, device=device)
            record = args.trace_every > 0 and step % args.trace_every == 0
            metrics = {}
            if d is not None:
                fake = model(z, c).detach()
                cc = c if args.original_critics else model.cond(c).detach()
                d_real, d_fake = d(x), d(fake)
                sd_real, sd_fake = sd(x, cc), sd(fake, cc)
                real_score = (d_real + sd_real) / 2
                fake_score = (d_fake + sd_fake) / 2
                gp = gradient_penalty(d, sd, x, fake, cc, device)
                loss_d = fake_score.mean() - real_score.mean() + args.lambda_gp * gp
                opt_d.zero_grad(set_to_none=True); opt_sd.zero_grad(set_to_none=True)
                loss_d.backward()
                if record:
                    metrics.update({
                        "d_adversarial_loss": (d_fake.mean() - d_real.mean()).detach(),
                        "sd_adversarial_loss": (sd_fake.mean() - sd_real.mean()).detach(),
                        "d_real_mean": d_real.detach().mean(),
                        "d_fake_mean": d_fake.detach().mean(),
                        "sd_real_mean": sd_real.detach().mean(),
                        "sd_fake_mean": sd_fake.detach().mean(),
                        "gradient_penalty": gp.detach(),
                        "d_preclip_norm": grad_norm(critic_parameters),
                        "sd_preclip_norm": grad_norm(supervised_parameters),
                    })
                d_sd_norm = torch.nn.utils.clip_grad_norm_(critic_parameters + supervised_parameters, 5.0)
                if record:
                    metrics.update(loss_critics=loss_d.detach(), d_sd_preclip_norm=d_sd_norm)
                opt_d.step(); opt_sd.step()
                losses.append(float(loss_d.detach()))
                if step % args.n_critic == 0:
                    fake = model(z, c)
                    d_generated = d(fake)
                    sd_generated = sd(fake, c if args.original_critics else model.cond(c))
                    loss_g = -((d_generated + sd_generated) / 2).mean()
                    opt.zero_grad(set_to_none=True); loss_g.backward()
                    g_norm = torch.nn.utils.clip_grad_norm_(generator_parameters, 1.0)
                    opt.step()
                    losses.append(float(loss_g.detach()))
                    metrics.update(loss_generator=loss_g.detach(), g_preclip_norm=g_norm,
                                   g_adv_d=-d_generated.detach().mean(),
                                   g_adv_sd=-sd_generated.detach().mean())
            elif args.name == "g4":
                recon, mu, logvar = model(x, c)
                recon_loss = F.mse_loss(recon, x)
                kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1).mean()
                loss = recon_loss + args.beta * kl
                opt.zero_grad(set_to_none=True); loss.backward()
                g_norm = torch.nn.utils.clip_grad_norm_(generator_parameters, 5.0)
                opt.step()
                losses.append(float(loss.detach()))
                if record:
                    metrics.update(loss_generator=loss.detach(), recon_loss=recon_loss.detach(),
                                   kl=kl.detach(), g_preclip_norm=g_norm)
            else:
                loss = model(x, c)
                opt.zero_grad(set_to_none=True); loss.backward()
                g_norm = torch.nn.utils.clip_grad_norm_(generator_parameters, 5.0)
                opt.step()
                losses.append(float(loss.detach()))
                if record:
                    metrics.update(loss_generator=loss.detach(), g_preclip_norm=g_norm)
            if record or (args.trace_every > 0 and d is not None and
                          step % args.n_critic == 0 and step // args.n_critic % args.trace_every == 0):
                values = {key: float(value) for key, value in metrics.items() if value is not None}
                for key, value in values.items():
                    components[key].append(value)
                with trace_path.open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps({"epoch": epoch, "step": step, **values}) + "\n")
            ema.update(model)
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "minutes": round((time.time() - t0) / 60, 2)}
        if components:
            rec["trace_stat"] = {key: {"n": len(values), "mean": float(np.mean(values)),
                                       "max": float(np.max(values))}
                                 for key, values in components.items()}
        exhausted = args.max_steps and step >= args.max_steps
        if epoch % args.val_every == 0 or epoch == args.epochs or exhausted:
            vm = copy.deepcopy(model)
            ema.copy_to(vm)
            val = validate(vm, rows, dev_idx, device)
            del vm
            rec.update(val)
            if val["mmd2"] < best["mmd"]:
                best = {"mmd": val["mmd2"], "epoch": epoch, "val": val,
                        "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()},
                        "ema": {k: v.detach().to("cpu", copy=True) for k, v in ema.shadow.items()},
                        "critic": ({k: v.detach().to("cpu", copy=True) for k, v in d.state_dict().items()} if d is not None else None),
                        "sd": ({k: v.detach().to("cpu", copy=True) for k, v in sd.state_dict().items()} if sd is not None else None)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    if best["state"] is None:
        best = {"mmd": 1e9, "epoch": args.epochs, "val": {}, "state": model.state_dict(),
                "ema": ema.shadow, "critic": (d.state_dict() if d is not None else None),
                "sd": (sd.state_dict() if sd is not None else None)}
    ckpt = {"model": best["state"], "ema": best["ema"], "critic": best.get("critic"), "sd": best.get("sd"),
            "name": args.name, "cond": args.cond, "cond_dim": cond_dim, "cond_source": args.cond_source, "args": vars(args),
            "stats": rows.stats(), "best_epoch": best["epoch"], "val": best["val"], "history": history}
    torch.save(ckpt, out / f"gen_{args.name}_{args.cond}.pt")
    torch.save({**ckpt, "model": model.state_dict(), "ema": ema.shadow,
                "critic": (d.state_dict() if d is not None else None),
                "sd": (sd.state_dict() if sd is not None else None),
                "checkpoint_role": "last", "last_epoch": epoch},
               out / f"gen_{args.name}_{args.cond}_last.pt")
    report = {"checkpoint": str(out / f"gen_{args.name}_{args.cond}.pt"), "best_epoch": best["epoch"],
              "val": best["val"], "params": sum(p.numel() for p in model.parameters()),
              "cond_params": sum(p.numel() for p in model.cond.parameters()),
              "elapsed_s": time.time() - t0}
    (out / f"gen_{args.name}_{args.cond}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()



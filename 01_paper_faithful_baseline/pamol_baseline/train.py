from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import PocketData
from .molecule_decoding import DECODER_FORMAT, canonicalize_smiles
from .models import (PocketConditioner, PaperGenerator, PaperMoleculeProjector,
                     UnsupervisedDiscriminator, SupervisedDiscriminator,
                     combined_score, gradient_penalty)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def rbf_mmd(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if len(x) > 512:
        x = x[np.random.default_rng(0).choice(len(x), 512, replace=False)]
    if len(y) > 512:
        y = y[np.random.default_rng(1).choice(len(y), 512, replace=False)]
    d = ((x[:, None] - x[None]) ** 2).sum(-1)
    bw = float(np.median(d[np.triu_indices(len(x), 1)])) if len(x) > 1 else 1.0
    bw = max(bw, 1e-6)
    def k(a, b):
        return np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / bw)
    return float(k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean())


@torch.no_grad()
def validate(conditioner, generator, molecule_encoder, data, device, max_groups=100, n_per_group=4, seed=1234):
    conditioner.eval(); generator.eval(); molecule_encoder.eval()
    idx = data.target_groups_representatives("dev", max_groups=max_groups)
    if not len(idx):
        raise RuntimeError("No development groups available")
    generated, real = [], []
    for start in range(0, len(idx), 4):
        rows = idx[start:start + 4]
        batch = data.graph_batch(rows, device=device, split="train")
        c = conditioner(batch)
        z = torch.randn(len(rows) * n_per_group, 512, device=device,
                        generator=torch.Generator(device=device).manual_seed(seed + int(rows[0])))
        c_rep = c.repeat_interleave(n_per_group, dim=0)
        fake = generator(z, c_rep)
        generated.append(fake.cpu().numpy())
        real.append(molecule_encoder(batch["molecule_input"]).cpu().numpy())
    score = rbf_mmd(np.concatenate(generated), np.concatenate(real))
    return {"molecule_feature_mmd2": score, "latent_mmd2": score,
            "n_dev_groups": int(len(idx)), "n_generated": int(len(idx) * n_per_group)}


def main():
    ap = argparse.ArgumentParser(description="Train the PAMol B0/E0 baseline with paper or public-DDC molecule representation.")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--molecule-representation", choices=["paper", "ddc"], default="paper",
                    help="paper=paper-described Morgan+5 physicochemical features; ddc=public GitHub ChEMBL DDC latent.")
    ap.add_argument("--graph-root", type=Path, required=True)
    ap.add_argument("--paper-decoder-checkpoint", type=Path, default=None,
                    help="Required for paper Morgan+physchem mode: pretrained supplementary projector+SMILES decoder checkpoint.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta1", type=float, default=0.5)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--lambda-gp", type=float, default=10.0)
    ap.add_argument("--n-critic", type=int, default=5)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--val-groups", type=int, default=100)
    ap.add_argument("--val-samples-per-group", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-steps", type=int, default=0, help="Debug only; 0 means full epochs.")
    args = ap.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.n_critic < 1:
        ap.error("epochs and n_critic must be positive; batch-size must be >=2")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        ap.error("CUDA requested but unavailable")
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "last.pt", "train_history.jsonl", "run_config.json"):
        p = args.out / name
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing run artifact: {p}")
    data = PocketData(args.data_root, args.graph_root, molecule_representation=args.molecule_representation)
    device = torch.device(args.device)
    conditioner = PocketConditioner().to(device)
    generator = PaperGenerator().to(device)
    molecule_encoder = (PaperMoleculeProjector(input_dim=data.molecule_input_dim).to(device)
                        if args.molecule_representation == "paper" else torch.nn.Identity().to(device))
    paper_decoder_checkpoint = None
    if args.molecule_representation == "paper":
        if args.paper_decoder_checkpoint is None:
            raise ValueError("Paper Morgan+physchem training requires --paper-decoder-checkpoint. Train it first with train_paper_decoder.py; the original paper/public code does not provide this decoder.")
        paper_decoder_checkpoint = torch.load(args.paper_decoder_checkpoint, map_location="cpu", weights_only=False)
        if paper_decoder_checkpoint.get("format") != DECODER_FORMAT:
            raise ValueError("--paper-decoder-checkpoint is not a supported supplementary Morgan+physchem decoder checkpoint")
        decoder_cfg = paper_decoder_checkpoint.get("config", {})
        if int(decoder_cfg.get("feature_dim", -1)) != data.molecule_input_dim:
            raise ValueError("Paper decoder feature dimension does not match rows_v2.npz")
        if paper_decoder_checkpoint.get("config", {}).get("rows_v2_sha256") != data.train_row_hash:
            raise ValueError("Paper decoder checkpoint was trained from a different rows_v2.npz")
        if paper_decoder_checkpoint.get("config", {}).get("feature_metadata") != data.molecule_feature_metadata:
            raise ValueError("Paper decoder feature configuration differs from rows_v2.npz")
        molecule_encoder.load_state_dict(paper_decoder_checkpoint["projector_state_dict"], strict=True)
        molecule_encoder.eval()
        for parameter in molecule_encoder.parameters():
            parameter.requires_grad_(False)
        decoder_train_smiles = set(paper_decoder_checkpoint.get("decoder_train_smiles", []))
        if not decoder_train_smiles:
            raise ValueError("Paper decoder checkpoint has no decoder_train_smiles manifest")
        kept_rows = []
        for row_idx in data.train_idx:
            try:
                canonical = canonicalize_smiles(str(data.tr["smiles"][int(row_idx)]))
            except Exception:
                continue
            if canonical in decoder_train_smiles:
                kept_rows.append(int(row_idx))
        data.train_idx = np.asarray(kept_rows, dtype=np.int64)
        if len(data.train_idx) < 2:
            raise ValueError("Fewer than two coord_ok training rows remain after restricting GAN training to decoder-training molecules")
    discriminator = UnsupervisedDiscriminator().to(device)
    supervised_discriminator = SupervisedDiscriminator().to(device)

    opt_cg = torch.optim.Adam(list(conditioner.parameters()) + list(generator.parameters()),
                              lr=args.lr, betas=(args.beta1, args.beta2))
    # In paper mode the feature projector is pretrained together with the
    # supplementary SMILES decoder and then frozen, so generated F_m vectors
    # remain in the decoder's learned input space. DDC mode uses identity.
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr,
                             betas=(args.beta1, args.beta2))
    opt_sd = torch.optim.Adam(supervised_discriminator.parameters(), lr=args.lr,
                              betas=(args.beta1, args.beta2))
    cfg = {**vars(args), "data_root": str(args.data_root.resolve()),
           "graph_root": str(args.graph_root.resolve()), "train_rows": len(data.train_idx),
           "dev_rows": len(data.dev_idx), "raw_train_rows": len(data.raw_train_idx),
           "raw_dev_rows": len(data.raw_dev_idx), "coordinate_subset": data.coordinate_subset,
           "train_dev_pocket_fingerprint": data.pocket_fingerprint(np.concatenate([data.train_idx, data.dev_idx])),
           "train_row_hash": data.train_row_hash,
           "test_split_loaded": False,
           "molecule_representation": args.molecule_representation,
           "molecule_input_dim": data.molecule_input_dim,
           "molecule_feature_metadata": data.molecule_feature_metadata,
           "molecule_feature_encoder": ("frozen 512-d Morgan+5 projector pretrained jointly with supplementary autoregressive SMILES decoder" if args.molecule_representation == "paper" else "identity over raw ChEMBL DDC 512-d latent"),
           "paper_decoder_checkpoint": str(args.paper_decoder_checkpoint.resolve()) if args.paper_decoder_checkpoint else None,
           "paper_decoder_provenance": ("supplementary implementation; original paper/public GitHub do not provide a Morgan+physchem-to-SMILES decoder" if args.molecule_representation == "paper" else None),
           "protein_condition": "trainable two-layer HGNN residue embeddings + residue-level TAPE ProteinBertModel 768-d + row-wise paper MCF -> masked mean 512-d",
           "objective": "Eq.13 WGAN-GP with separately optimized D and supervised D",
           "checkpoint_selection": "minimum development molecule-representation MMD; test split is not used"}
    (args.out / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    best_mmd = float("inf"); best_epoch = -1; best_state = None
    history_path = args.out / "train_history.jsonl"
    step = 0; t0 = time.time()
    train_idx = data.train_idx.copy()

    for epoch in range(1, args.epochs + 1):
        conditioner.train(); generator.train(); discriminator.train(); supervised_discriminator.train()
        molecule_encoder.eval()
        order = np.random.default_rng(args.seed + epoch).permutation(train_idx)
        d_losses, g_losses, gp_losses = [], [], []
        for batch_idx, start in enumerate(range(0, len(order), args.batch_size)):
            ids = order[start:start + args.batch_size]
            if len(ids) < 2:
                continue
            batch = data.graph_batch(ids, device=device, split="train")
            with torch.no_grad():
                condition_d = conditioner(batch)
                z_d = torch.randn(len(ids), 512, device=device)
                fake_d = generator(z_d, condition_d).detach()

            # Eq. (13): update both discriminators, not just the unsupervised one.
            opt_d.zero_grad(set_to_none=True); opt_sd.zero_grad(set_to_none=True)
            real = molecule_encoder(batch["molecule_input"])
            real_score = combined_score(discriminator, supervised_discriminator, real, condition_d)
            fake_score = combined_score(discriminator, supervised_discriminator, fake_d, condition_d)
            gp = gradient_penalty(discriminator, supervised_discriminator, real, fake_d, condition_d)
            d_loss = -real_score.mean() + fake_score.mean() + args.lambda_gp * gp
            d_loss.backward()
            opt_d.step(); opt_sd.step()

            # Generator step: freeze critic parameters but keep gradients through
            # the condition path so HGNN and MCF are trained end-to-end with G.
            if (batch_idx % args.n_critic) == 0:
                for p in discriminator.parameters(): p.requires_grad_(False)
                for p in supervised_discriminator.parameters(): p.requires_grad_(False)
                opt_cg.zero_grad(set_to_none=True)
                condition_g = conditioner(batch)
                z_g = torch.randn(len(ids), 512, device=device)
                fake_g = generator(z_g, condition_g)
                g_loss = -combined_score(discriminator, supervised_discriminator,
                                         fake_g, condition_g).mean()
                g_loss.backward()
                opt_cg.step()
                for p in discriminator.parameters(): p.requires_grad_(True)
                for p in supervised_discriminator.parameters(): p.requires_grad_(True)
                g_losses.append(float(g_loss.detach()))
            d_losses.append(float(d_loss.detach())); gp_losses.append(float(gp.detach()))
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        record = {"epoch": epoch, "step": step,
                  "d_loss": float(np.mean(d_losses)) if d_losses else None,
                  "g_loss": float(np.mean(g_losses)) if g_losses else None,
                  "gradient_penalty": float(np.mean(gp_losses)) if gp_losses else None,
                  "elapsed_seconds": time.time() - t0}
        if epoch % args.val_every == 0 or epoch == 1 or epoch == args.epochs or (args.max_steps and step >= args.max_steps):
            val = validate(conditioner, generator, molecule_encoder, data, device, args.val_groups,
                           args.val_samples_per_group, args.seed + 77)
            record.update({"validation": val})
            if val["molecule_feature_mmd2"] < best_mmd:
                best_mmd = val["molecule_feature_mmd2"]; best_epoch = epoch
                best_state = {
                    "conditioner": {k: v.detach().cpu().clone() for k, v in conditioner.state_dict().items()},
                    "generator": {k: v.detach().cpu().clone() for k, v in generator.state_dict().items()},
                    "discriminator": {k: v.detach().cpu().clone() for k, v in discriminator.state_dict().items()},
                    "supervised_discriminator": {k: v.detach().cpu().clone() for k, v in supervised_discriminator.state_dict().items()},
                    "molecule_encoder": {k: v.detach().cpu().clone() for k, v in molecule_encoder.state_dict().items()},
                    "paper_decoder_checkpoint": str(args.paper_decoder_checkpoint.resolve()) if args.paper_decoder_checkpoint else None,
                }
                torch.save({"format": "pamol-paper-method-baseline-v3", "epoch": epoch,
                            "train_row_hash": data.train_row_hash,
                            "config": cfg, "validation": val, **best_state}, args.out / "best.pt")
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    torch.save({"format": "pamol-paper-method-baseline-v3", "epoch": epoch,
                "train_row_hash": data.train_row_hash,
                "config": cfg, "best_epoch": best_epoch, "best_validation_molecule_feature_mmd2": best_mmd,
                "conditioner": conditioner.state_dict(), "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "supervised_discriminator": supervised_discriminator.state_dict(),
                "molecule_encoder": molecule_encoder.state_dict(),
                "paper_decoder_checkpoint": str(args.paper_decoder_checkpoint.resolve()) if args.paper_decoder_checkpoint else None}, args.out / "last.pt")
    print(json.dumps({"best_epoch": best_epoch, "best_validation_molecule_feature_mmd2": best_mmd,
                      "checkpoint": str(args.out / "best.pt"),
                      "elapsed_seconds": time.time() - t0}, indent=2), flush=True)


if __name__ == "__main__":
    main()

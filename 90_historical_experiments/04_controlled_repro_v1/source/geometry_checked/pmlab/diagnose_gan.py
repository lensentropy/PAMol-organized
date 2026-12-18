#!/usr/bin/env python3
"""D6 paired held-out condition tests and within-pocket latent diversity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import RowData
from .mismatches import cross_group_permutation
from .models import Critic, OriginalCritic, SupervisedCritic, make_generator
from .train_generator import z_dim_for


def binary_auc(positives, negatives):
    p = np.asarray(positives).ravel()
    n = np.asarray(negatives).ravel()
    return float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]))


def paired_summary(correct, wrong):
    gap = correct - wrong
    return {
        "auc": binary_auc(correct, wrong),
        "mean_correct": float(correct.mean()),
        "mean_wrong": float(wrong.mean()),
        "mean_paired_gap": float(gap.mean()),
        "paired_preference": float(np.mean((gap > 0) + 0.5 * (gap == 0))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--trace", type=Path, help="Paired checkpoint's training trace JSONL.")
    parser.add_argument("--dev-groups", type=int, default=100)
    parser.add_argument("--attempts", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.attempts < 2:
        parser.error("--attempts must be at least two for within-pocket diversity")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if ckpt["name"] not in {"g0", "g1", "g1deep", "g2", "g3"} or ckpt.get("critic") is None or ckpt.get("sd") is None:
        raise ValueError(f"{args.ckpt} is missing one or both GAN critics.")
    rows = RowData(args.data, ckpt.get("cond_source", "e0"))
    dev = np.flatnonzero(rows.is_dev)
    _, first = np.unique(rows.group[dev], return_index=True)
    selected = dev[np.sort(first)[:args.dev_groups]]
    groups = rows.group[selected]
    donors = cross_group_permutation(groups, args.seed + 1)

    gen = make_generator(ckpt["name"], ckpt["cond"]).to(args.device)
    gen.load_state_dict(ckpt.get("ema", ckpt["model"]))
    original = ckpt.get('args', {}).get('original_critics', False)
    d = (OriginalCritic() if original else Critic(512)).to(args.device)
    d.load_state_dict(ckpt["critic"])
    sd = (OriginalCritic(conditional=True) if original else SupervisedCritic(gen.cond.out_dim)).to(args.device)
    sd.load_state_dict(ckpt["sd"])
    gen.eval(); d.eval(); sd.eval()
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    x = torch.from_numpy(rows.x_z[selected]).to(args.device)
    c = torch.from_numpy(rows.cond[selected]).to(args.device)

    with torch.inference_mode():
        cc = c if original else gen.cond(c)
        cw = cc[donors.tolist()]
        z = torch.randn(len(c) * args.attempts, z_dim_for(gen), generator=rng, device=args.device)
        fake = gen(z, c.repeat_interleave(args.attempts, dim=0))
        d_real = d(x).cpu().numpy()
        d_fake = d(fake).cpu().numpy()
        real_correct = sd(x, cc).cpu().numpy()
        real_wrong = sd(x, cw).cpu().numpy()
        fake_correct = sd(fake, cc.repeat_interleave(args.attempts, dim=0)).cpu().numpy()
        fake_wrong = sd(fake, cw.repeat_interleave(args.attempts, dim=0)).cpu().numpy()
        pools = fake.reshape(len(c), args.attempts, -1).cpu().numpy()

    cosine = []
    unique_fraction = []
    noise_radius = []
    upper = np.triu_indices(args.attempts, k=1)
    for pool in pools:
        normalized = pool / np.maximum(np.linalg.norm(pool, axis=1, keepdims=True), 1e-12)
        cosine.append(float((normalized @ normalized.T)[upper].mean()))
        unique_fraction.append(len(np.unique(np.round(pool, 3), axis=0)) / len(pool))
        noise_radius.append(float(np.linalg.norm(pool - pool.mean(axis=0), axis=1).mean()))

    report = {
        "checkpoint": str(args.ckpt.resolve()),
        "condition_source": rows.cond_source,
        "split": "dev",
        "seed": args.seed,
        "attempts_per_group": args.attempts,
        "n_groups": len(groups),
        "d_real_vs_fake_auc": binary_auc(d_real, d_fake),
        "sd_real_correct_vs_wrong": paired_summary(real_correct, real_wrong),
        "sd_fake_correct_vs_wrong": paired_summary(fake_correct, fake_wrong),
        "mean_within_group_latent_cosine": float(np.mean(cosine)),
        "mean_within_group_unique_rounded_latent_fraction": float(np.mean(unique_fraction)),
        "mean_within_group_noise_radius": float(np.mean(noise_radius)),
        "train_trace": str(args.trace.resolve()) if args.trace else None,
        "paired_scores": [
            {
                "row": int(selected[i]),
                "group": int(groups[i]),
                "wrong_row": int(selected[donors[i]]),
                "wrong_group": int(groups[donors[i]]),
                "real_correct": float(real_correct[i].item()),
                "real_wrong": float(real_wrong[i].item()),
                "fake_correct_mean": float(fake_correct[i * args.attempts : (i + 1) * args.attempts].mean()),
                "fake_wrong_mean": float(fake_wrong[i * args.attempts : (i + 1) * args.attempts].mean()),
                "within_group_latent_cosine": cosine[i],
                "within_group_unique_rounded_latent_fraction": unique_fraction[i],
            }
            for i in range(len(groups))
        ],
    }
    if args.trace and not args.trace.is_file():
        parser.error(f"training trace does not exist: {args.trace}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "paired_scores"}, indent=2))


if __name__ == "__main__":
    main()

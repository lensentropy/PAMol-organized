#!/usr/bin/env python3
"""Sample latents from one generator checkpoint under correct/wrong/no condition."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import RowData
from .models import make_generator
from .train_generator import EMA, sample_model, z_dim_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--attempts", type=int, default=1000)
    ap.add_argument("--dev-groups", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cond-mode", default="correct", choices=["correct", "wrong", "none"])
    ap.add_argument("--steps", type=int, default=0, help="0 = model default")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--use-raw", action="store_true")
    ap.add_argument("--cond-source", default="")
    args = ap.parse_args()
    device = args.device
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    name, cond = ck["name"], ck["cond"]
    model = make_generator(name, cond, cond_dim=ck.get("cond_input_dim", 768)).to(device)
    state = ck["model"] if args.use_raw else ck.get("ema", ck["model"])
    model.load_state_dict(state)
    model.eval()
    cond_source = args.cond_source or ck.get("cond_source", "e0")
    rows = RowData(args.data, cond_source)
    if args.split == "test":
        idx = np.arange(len(rows.test_cond))
        conds = rows.test_cond.copy()
        keys = rows.pockets.test_keys
        groups = rows.test_group
        smiles_ref = rows.test_smiles
        pdb = list(rows.pockets.te["pdb_path"])
    else:
        dev = np.flatnonzero(rows.is_dev)
        # one representative row per dev target_group, up to dev-groups
        chosen, seen = [], set()
        for r in dev:
            g = int(rows.group[r])
            if g not in seen:
                seen.add(g); chosen.append(int(r))
            if len(chosen) >= args.dev_groups:
                break
        idx = np.asarray(chosen)
        conds = rows.cond[idx].copy()
        keys = [str(rows.pockets.train_keys[r]) for r in idx]
        groups = rows.group[idx]
        smiles_ref = [rows.train_smiles[r] for r in idx]
        pdb = [str(rows.pockets.tr["pdb_path"][r]) for r in idx]
    if args.cond_mode == "none":
        conds = np.zeros_like(conds)
    elif args.cond_mode == "wrong":
        # deterministic derangement of pocket conditions
        rng = np.random.default_rng(12345 + args.seed)
        perm = rng.permutation(len(conds))
        if len(conds) > 1:
            while np.any(perm == np.arange(len(conds))):
                perm = rng.permutation(len(conds))
        conds = conds[perm]
    n = len(idx)
    out_lat = np.zeros((n * args.attempts, 512), np.float32)
    out_rows = np.zeros(n * args.attempts, np.int64)
    out_attempt = np.zeros(n * args.attempts, np.int64)
    z_dim = z_dim_for(model)
    steps = args.steps if args.steps > 0 else None
    t0 = time.time()
    for j, r in enumerate(idx):
        c = torch.from_numpy(conds[j]).to(device)[None].repeat(args.attempts, 1)
        g = torch.Generator(device=device).manual_seed(args.seed * 1000003 + int(r) * 1009)
        z = torch.randn(args.attempts, z_dim, device=device, generator=g)
        with torch.no_grad():
            x = sample_model(model, z, c, steps=steps)
        x = x.cpu().numpy() * rows.x_std + rows.x_mean
        sl = slice(j * args.attempts, (j + 1) * args.attempts)
        out_lat[sl] = x
        out_rows[sl] = r
        out_attempt[sl] = np.arange(args.attempts)
        if (j + 1) % 10 == 0:
            print(f"{j+1}/{n} rows, {time.time()-t0:.1f}s", flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", out_lat)
    np.save(out / "conditions.npy", np.asarray(conds, np.float32))
    df = pd.DataFrame({"row_index": np.repeat(idx, args.attempts), "attempt": out_attempt,
                       "group": np.repeat(groups, args.attempts),
                       "key": np.repeat(keys, args.attempts),
                       "pdb_path": np.repeat(pdb, args.attempts),
                       "ref_smiles": np.repeat(smiles_ref, args.attempts)})
    df.to_csv(out / "attempts.csv", index=False)
    meta = {"checkpoint": str(Path(args.ckpt).resolve()), "name": name, "cond": cond,
            "split": args.split, "cond_mode": args.cond_mode, "attempts_per_row": args.attempts,
            "n_rows": int(n), "n_unique_groups": int(len(np.unique(groups))),
            "seed": args.seed, "steps": steps, "seconds": time.time() - t0,
            "z_dim": z_dim, "use_raw": bool(args.use_raw), "cond_source": cond_source}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()



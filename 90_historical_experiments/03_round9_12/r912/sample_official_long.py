#!/usr/bin/env python3
"""Generate the first official-protocol batch for a PAMol long-run checkpoint.

Official `TrainModelRunner.condition_sample` repeats the pocket condition
25,600 times, samples z ~ N(0, 1), decodes the batch with the frozen DDC and
keeps repeating only while the accumulated valid-SMILES list is shorter than
100.  This script produces the first 25,600-sample batch per test row for the
2000-epoch long-run checkpoints (`long_concat`, `long_cross`, `long_hgnn`).
Post-decode validation/evaluation is done by the canonical `evaluation/official_evaluate.py`; if any row has fewer
than 100 length-filtered valid SMILES, a follow-up batch is required there.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pmlab.data import RowData
from r912.graph_matching import GraphMatchNet
from r912.hgnn_exact import HGNN768, MCFLowRank
from r912.official_pamol import G1
from r912.train_combined_condition import ConcatFusion


def load_conditions(ckpt_path, data_root, device, enc_path, seq_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rows = RowData(data_root)
    b = rows.pockets.test_graph_batch(device)
    seq = torch.from_numpy(
        np.asarray(
            np.load(seq_path)[rows.pockets.test_graph_index.astype(np.int64)],
            dtype=np.float32,
        )
    ).to(device)
    if "mode" in ck:
        mode = ck["mode"]
        base = GraphMatchNet("sage", "nce").to(device)
        base.load_state_dict(
            torch.load(enc_path, map_location="cpu", weights_only=False)["model"]
        )
        base.eval()
        if mode == "concat":
            fuse = ConcatFusion().to(device)
        elif mode == "cross":
            fuse = MCFLowRank(seq_dim=768).to(device)
        else:
            raise ValueError(f"unsupported combined mode: {mode}")
        fuse.load_state_dict(ck["fuse"])
        fuse.eval()
        g = G1(cond_dim=512).to(device)
        g.load_state_dict(ck.get("g_ema", ck["g"]))
        g.eval()
        with torch.no_grad():
            s = base.pocket(b["x"], b["g"], b["mask"], b["coords"])
            cond = fuse(s, seq)
        info = {"kind": "combined", "mode": mode}
    elif {"h", "mcf", "g"}.issubset(ck):
        h = HGNN768().to(device)
        mcf = MCFLowRank().to(device)
        g = G1(cond_dim=512).to(device)
        h.load_state_dict(ck["h"])
        mcf.load_state_dict(ck["mcf"])
        g.load_state_dict(ck.get("g_ema", ck["g"]))
        h.eval()
        mcf.eval()
        g.eval()
        with torch.no_grad():
            cond = mcf(h(b["x"], b["g"], b["mask"]), seq)
        info = {"kind": "hgnn"}
    else:
        raise KeyError(f"unknown checkpoint keys: {list(ck)}")
    return rows, g, cond, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="/home/jiangtao/pamol-modlab/data")
    ap.add_argument(
        "--enc",
        default="/home/jiangtao/pamol-round912/checkpoints/encoder_sage_nce.pt",
    )
    ap.add_argument(
        "--seq",
        default="/home/jiangtao/bwm-pamol/data/features/proteinbert_test_768.npy",
    )
    ap.add_argument("--batch", type=int, default=25600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    device = args.device
    torch.set_grad_enabled(False)
    rows, g, cond, info = load_conditions(args.ckpt, args.data, device, args.enc, args.seq)
    n_all = len(cond)
    n_rows = n_all if args.max_rows <= 0 else min(n_all, args.max_rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lat = np.lib.format.open_memmap(
        out / "latents.npy", mode="w+", dtype=np.float32, shape=(n_rows * args.batch, 512)
    )
    t0 = time.time()
    for i in range(n_rows):
        c = cond[i].unsqueeze(0).repeat(args.batch, 1)
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed * 1000003 + i * 1009)
        z = torch.randn(args.batch, 512, device=device, generator=gen)
        x = g(z, c).cpu().numpy()
        x = (x * rows.x_std + rows.x_mean).astype(np.float32)
        lat[i * args.batch : (i + 1) * args.batch] = x
        if (i + 1) % 5 == 0 or i + 1 == n_rows:
            print(f"row {i + 1}/{n_rows} elapsed {time.time() - t0:.1f}s", flush=True)
    lat.flush()

    keys = np.asarray([str(x) for x in rows.pockets.te["key"]])
    groups = np.asarray(rows.test_group)
    attempts = pd.DataFrame(
        {
            "row_index": np.repeat(np.arange(n_rows), args.batch),
            "attempt": np.tile(np.arange(args.batch), n_rows),
            "key": np.repeat(keys[:n_rows], args.batch),
            "group": np.repeat(groups[:n_rows], args.batch),
        }
    )
    attempts.to_csv(out / "attempts.csv", index=False)
    meta = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "protocol": "official_candidate_batch_first_25600",
        "batch_per_row": args.batch,
        "n_rows": n_rows,
        "seed": args.seed,
        "seconds": time.time() - t0,
        "data": args.data,
        "condition": info,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()

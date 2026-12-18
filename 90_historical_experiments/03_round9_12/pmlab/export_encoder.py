#!/usr/bin/env python3
"""Export per-row F_p for an encoder arm (E0-E8) for cross combinations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import PocketData, seq_to_ids
from .encoders import CachedProjectionEncoder, FeatureAligner, build_encoder
from .mcf import load_frozen_mcf


def pad_ids(seqs, max_len=1024):
    ids = np.zeros((len(seqs), max_len), np.int64); mask = np.zeros((len(seqs), max_len), bool)
    for i, s in enumerate(seqs):
        a, b = seq_to_ids(s, max_len); ids[i, :len(a)] = a; mask[i, :len(b)] = True
    L = mask.sum(1); ids = ids[:, :L.max()]; mask = mask[:, :L.max()]
    return torch.from_numpy(ids), torch.from_numpy(mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--mcf", default=str(Path.home() / "bwm-pamol/r3/fields_pfull/hgnn_mcf_full_latest.pth"))
    ap.add_argument("--out", default=str(Path.home() / "pamol-modlab/encoder_fp"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    data = PocketData(args.data)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.name == "e0":
        tr = data.fp.copy(); te = data.test_fp.copy()
        meta = {"name": "e0", "note": "frozen exact HGNN+MCF Fp"}
    else:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        name = ck["name"]; kind = ck["kind"]
        if kind == "sequence_cache":
            in_dim = 640 if ck["args"].get("cache_name") == "esm2_640" else 1024
            enc = CachedProjectionEncoder(in_dim)
            cache_tr = data.caches[ck["args"]["cache_name"]][0]
            cache_te = data.caches[ck["args"]["cache_name"]][1]
        else:
            enc, _ = build_encoder(name)
            cache_tr = cache_te = None
        enc.load_state_dict(ck["model"]); enc.to(args.device).eval()
        align = FeatureAligner(768); align.load_state_dict(ck["aligner"]); align.to(args.device).eval()
        _, mcf = load_frozen_mcf(args.mcf, device=args.device)
        tr = np.zeros((len(data.fp), 768), np.float32); te = np.zeros((len(data.test_fp), 768), np.float32)
        with torch.no_grad():
            if kind == "structure":
                for s in range(0, len(tr), args.batch):
                    ii = np.arange(s, min(len(tr), s + args.batch))
                    b = data.graph_batch(ii, args.device)
                    ph = align(enc(b["x"], b["g"], b["mask"], b["coords"]))
                    tr[ii] = mcf(ph, b["ps"]).cpu().numpy()
                b = data.test_graph_batch(args.device)
                te = mcf(align(enc(b["x"], b["g"], b["mask"], b["coords"])), b["ps"]).cpu().numpy()
            elif kind == "sequence_cache":
                for s in range(0, len(tr), args.batch):
                    ii = np.arange(s, min(len(tr), s + args.batch))
                    ph = torch.from_numpy(data.ph[ii]).to(args.device)
                    ps = align(enc(torch.from_numpy(cache_tr[ii]).to(args.device)))
                    tr[ii] = mcf(ph, ps).cpu().numpy()
                ph = torch.from_numpy(data.test_ph).to(args.device)
                ps = align(enc(torch.from_numpy(cache_te).to(args.device)))
                te = mcf(ph, ps).cpu().numpy()
            else:
                for s in range(0, len(tr), args.batch):
                    ii = np.arange(s, min(len(tr), s + args.batch))
                    seqs = [data.train_seq[i] for i in ii]
                    ids, mask = pad_ids(seqs); ids, mask = ids.to(args.device), mask.to(args.device)
                    ph = torch.from_numpy(data.ph[ii]).to(args.device)
                    ps = align(enc(seqs=seqs, ids=ids, mask=mask))
                    tr[ii] = mcf(ph, ps).cpu().numpy()
                ids, mask = pad_ids(data.test_seq); ids, mask = ids.to(args.device), mask.to(args.device)
                ph = torch.from_numpy(data.test_ph).to(args.device)
                te = mcf(ph, align(enc(seqs=data.test_seq, ids=ids, mask=mask))).cpu().numpy()
        meta = {"name": name, "kind": kind, "best_epoch": ck.get("best_epoch"), "val": ck.get("val")}
    unit_tr = tr / np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-9) * np.sqrt(768)
    unit_te = te / np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-9) * np.sqrt(768)
    np.save(out / f"{args.name}_train.npy", unit_tr.astype(np.float32))
    np.save(out / f"{args.name}_test.npy", unit_te.astype(np.float32))
    meta.update({"n_train": len(tr), "n_test": len(te),
                 "cos_to_e0_test": float(F.cosine_similarity(
                     torch.from_numpy(unit_te), torch.from_numpy(data.test_fp_unit), dim=1).mean())})
    (out / f"{args.name}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

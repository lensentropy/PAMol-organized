#!/usr/bin/env python3
"""Cache frozen ESM-2 150M and ProtT5-XL half sequence embeddings.

Only 1,115 target groups (and 47 test rows) exist; identical sequences are
encoded once and mapped back to all 53,268 official rows.  The PLM backbones are
frozen; E5/E6 train a projection on these cached features.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def unique_map(seqs):
    uniq, inv = [], []
    pos = {}
    for s in seqs:
        if s not in pos:
            pos[s] = len(uniq); uniq.append(s)
        inv.append(pos[s])
    return uniq, np.asarray(inv, np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--models", default=str(Path.home() / "bwm-pamol/hf_models"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--which", default="both", choices=["esm2", "prott5", "both"])
    args = ap.parse_args()
    root = Path(args.data)
    tr = np.load(root / "rows_v2.npz", allow_pickle=True)
    te = np.load(root / "test_rows_v2.npz", allow_pickle=True)
    seq_tr = [str(s) for s in tr["seq"]]
    seq_te = [str(s) for s in te["seq"]]
    uniq, inv_tr = unique_map(seq_tr)
    extra = [s for s in seq_te if s not in set(uniq)]
    allseq = uniq + extra
    pos = {s: i for i, s in enumerate(allseq)}
    inv_te = np.asarray([pos[s] for s in seq_te], np.int64)
    print(f"train rows {len(seq_tr)} unique train {len(uniq)} test rows {len(seq_te)} extra test {len(extra)}", flush=True)
    dev = args.device
    if args.which in ("esm2", "both"):
        from transformers import AutoModel, AutoTokenizer
        model_dir = Path(args.models) / "esm2_150m"
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModel.from_pretrained(model_dir).to(dev).eval()
        out = np.zeros((len(allseq), model.config.hidden_size), np.float32)
        t0 = time.time()
        with torch.no_grad():
            for s in range(0, len(allseq), args.batch):
                batch = allseq[s:s + args.batch]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(dev)
                h = model(**enc).last_hidden_state
                m = enc["attention_mask"].clone(); m[:, 0] = 0
                m[torch.arange(m.size(0)), enc["attention_mask"].sum(1) - 1] = 0
                pooled = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
                out[s:s + len(batch)] = pooled.float().cpu().numpy()
                if (s // args.batch) % 20 == 0:
                    print("esm2", s, len(allseq), f"{time.time()-t0:.1f}s", flush=True)
        emb_tr = out[inv_tr]
        emb_te = out[inv_te]
        np.save(root / "esm2_640_train.npy", emb_tr)
        np.save(root / "esm2_640_test.npy", emb_te)
        print("esm2 done", emb_tr.shape, emb_te.shape, flush=True)
    if args.which in ("prott5", "both"):
        from transformers import T5EncoderModel, T5Tokenizer
        model_dir = Path(args.models) / "prott5_xl_half"
        tok = T5Tokenizer.from_pretrained(model_dir, do_lower_case=False)
        model = T5EncoderModel.from_pretrained(model_dir, torch_dtype=torch.float16).to(dev).eval()
        out = np.zeros((len(allseq), 1024), np.float32)
        t0 = time.time()
        with torch.no_grad():
            for s in range(0, len(allseq), args.batch):
                batch = [" ".join(x) for x in allseq[s:s + args.batch]]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(dev)
                h = model(**enc).last_hidden_state.float()
                m = enc["attention_mask"][..., None].float()
                pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
                out[s:s + len(batch)] = pooled.cpu().numpy()
                if (s // args.batch) % 20 == 0:
                    print("prott5", s, len(allseq), f"{time.time()-t0:.1f}s", flush=True)
        emb_tr = out[inv_tr]
        emb_te = out[inv_te]
        np.save(root / "prott5_1024_train.npy", emb_tr)
        np.save(root / "prott5_1024_test.npy", emb_te)
        print("prott5 done", emb_tr.shape, emb_te.shape, flush=True)
    (root / "plm_cache_manifest.json").write_text(json.dumps({
        "n_unique_train": len(uniq), "n_extra_test": len(extra),
        "esm2": "facebook/esm2_t30_150M_UR50D frozen; mean pool excl CLS/EOS",
        "prott5": "Rostlab/prot_t5_xl_half_uniref50-enc frozen; fp16; mean pool",
        "rows": int(len(seq_tr)), "test_rows": int(len(seq_te)),
    }, indent=1))


if __name__ == "__main__":
    main()


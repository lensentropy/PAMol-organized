#!/usr/bin/env python3
"""Parallel official-DDC decoding on CPU, merging per-chunk CSVs."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--python", default="/home/jiangtao/bwm-pamol/env-ddc/bin/python")
    ap.add_argument("--decoder", default="/home/jiangtao/bwm-pamol/code/bwm/decode_ddc.py")
    ap.add_argument("--repo", default="/home/jiangtao/bwm-pamol/data/official/PAMol")
    ap.add_argument("--model", default="/home/jiangtao/bwm-pamol/data/chembl_pretrained_cpu.zip")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    lat = np.load(args.latents, mmap_mode="r")
    n = len(lat) if not args.limit else min(len(lat), args.limit)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    chunks = np.array_split(np.arange(n), args.workers)
    idx_dir = out / "indices"; idx_dir.mkdir(exist_ok=True)
    tasks = []
    for w, ids in enumerate(chunks):
        p = idx_dir / f"chunk_{w:02d}.npy"
        np.save(p, ids.astype(np.int64))
        tasks.append((w, p, out / f"part_{w:02d}.csv"))
    t0 = time.time()

    def run(t):
        w, ids, dest = t
        if dest.is_file() and len(pd.read_csv(dest)) == len(np.load(ids)):
            return w, 0
        cmd = [args.python, args.decoder, "--latents", args.latents, "--out", str(dest),
               "--repo", args.repo, "--model", args.model, "--indices", str(ids),
               "--temp", str(args.temp), "--device", args.device]
        r = subprocess.run(cmd, capture_output=True, text=True)
        (out / f"part_{w:02d}.log").write_text((r.stdout or "") + "\n" + (r.stderr or ""))
        return w, r.returncode

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(run, tasks))
    bad = [w for w, rc in results if rc != 0]
    if bad:
        raise SystemExit(f"decode workers failed: {bad}")
    parts = [pd.read_csv(t[2]) for t in tasks]
    df = pd.concat(parts, ignore_index=True).sort_values("idx").reset_index(drop=True)
    df.to_csv(out / "decoded.csv", index=False)
    print(f"decoded {len(df)} in {time.time()-t0:.1f}s valid {int(df.valid.sum())} ({df.valid.mean():.4f})")


if __name__ == "__main__":
    main()

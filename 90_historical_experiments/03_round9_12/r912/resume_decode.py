#!/usr/bin/env python3
"""Resume an official-DDC decode from existing part CSVs (after stopping workers)."""
from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np


def read_parts(decode_dir: Path):
    rows = {}
    files = (
        sorted(decode_dir.glob("part_*.csv"))
        + sorted(decode_dir.glob("part_*.csv.tmp"))
        + sorted(decode_dir.glob("recover_part_*.csv"))
    )
    for f in files:
        if not f.is_file():
            continue
        with f.open(newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                if len(row) != 3:
                    continue
                try:
                    idx = int(row[0])
                    int(row[2])
                except Exception:
                    continue
                if 0 <= idx and idx not in rows:
                    rows[idx] = row
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-dir", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--python", default="/home/jiangtao/bwm-pamol/env-ddc/bin/python")
    ap.add_argument("--decoder", default="/home/jiangtao/bwm-pamol/code/bwm/decode_ddc.py")
    ap.add_argument("--repo", default="/home/jiangtao/bwm-pamol/data/official/PAMol")
    ap.add_argument("--model", default="/home/jiangtao/bwm-pamol/data/chembl_pretrained_cpu.zip")
    args = ap.parse_args()
    arm = Path(args.arm_dir)
    lat = arm / "latents.npy"
    decode_dir = arm / "decode"
    n = len(np.load(lat, mmap_mode="r"))
    rows = read_parts(decode_dir)
    if (decode_dir / "decoded.csv").is_file():
        with (decode_dir / "decoded.csv").open(newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                if len(row) == 3:
                    try:
                        rows[int(row[0])] = row
                    except Exception:
                        pass
    missing = np.asarray([i for i in range(n) if i not in rows], dtype=np.int64)
    print(f"existing={len(rows)} missing={len(missing)} total={n}", flush=True)
    if len(missing):
        idx_dir = decode_dir / "recover_indices"
        idx_dir.mkdir(parents=True, exist_ok=True)
        chunks = np.array_split(missing, args.workers)
        procs = []
        outs = []
        for i, ids in enumerate(chunks):
            if len(ids) == 0:
                continue
            ip = idx_dir / f"chunk_{i:02d}.npy"
            op = decode_dir / f"recover_part_{i:02d}.csv"
            np.save(ip, ids)
            outs.append(op)
            cmd = [
                args.python,
                args.decoder,
                "--latents",
                str(lat),
                "--out",
                str(op),
                "--repo",
                args.repo,
                "--model",
                args.model,
                "--indices",
                str(ip),
                "--temp",
                "0.0",
                "--device",
                "cpu",
            ]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        bad = []
        for i, p in enumerate(procs):
            rc = p.wait()
            if rc != 0:
                bad.append((i, rc))
        if bad:
            raise SystemExit(f"resume decode workers failed: {bad}")
        rows = read_parts(decode_dir)
    if len(rows) != n:
        have = set(rows)
        still = [i for i in range(n) if i not in have]
        raise SystemExit(f"incomplete after resume: have {len(rows)}/{n}; first missing {still[:10]}")
    out = decode_dir / "decoded.csv"
    tmp = out.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "smiles", "valid"])
        for i in range(n):
            w.writerow(rows[i])
    tmp.replace(out)
    print(f"wrote {out} with {n} rows", flush=True)


if __name__ == "__main__":
    main()

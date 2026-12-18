"""Pack the hypergraph npz files into two flat in-memory arrays so the GPU is not starved.

Measured: GPU utilisation was 1-2% while training, because every step np.load's 16 small npz files
(~1.5 ms each). Packing removes that cost; the cache holds INPUT features only (never encoder
outputs), so it is safe for end-to-end training as well as frozen-encoder variants.

Layout (float16 to halve RAM):
    x_cache.npy : (N_pairs, MAXN, 34)
    g_cache.npy : (N_pairs, MAXN, MAXN)
    len_cache.npy : (N_pairs,)
Index = the official row index (feat_row), so load_batch can look up by row directly.
"""
import argparse
import json
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxn", type=int, default=128)
    ap.add_argument("--out", default=str(W / "dev_split/graph_cache"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ad = np.load(W / "adapter_data/train.npz")
    feat_row = ad["feat_row"]
    n = len(feat_row)
    gdir = FEAT / "hgnn_graphs/train"

    # find the true max node count over a sample, then size the cache
    rng = np.random.default_rng(0)
    sample = rng.choice(n, 3000, replace=False)
    mx = 0
    for i in sample:
        p = gdir / f"{int(feat_row[i]):06d}.npz"
        if p.exists():
            with np.load(p) as d:
                mx = max(mx, d["x"].shape[0])
    MAXN = min(args.maxn, max(64, int(np.ceil(mx / 16) * 16) + 16))
    print(f"max nodes in sample {mx} -> cache MAXN {MAXN}", flush=True)

    X = np.zeros((n, MAXN, 34), dtype=np.float16)
    G = np.zeros((n, MAXN, MAXN), dtype=np.float16)
    L = np.zeros(n, dtype=np.int16)
    missing = 0
    for i in range(n):
        p = gdir / f"{int(feat_row[i]):06d}.npz"
        if not p.exists():
            missing += 1
            continue
        with np.load(p) as d:
            x = d["x"].astype(np.float16)
            g = d["g"].astype(np.float16)
        k = min(x.shape[0], MAXN)
        X[i, :k] = x[:k]
        G[i, :k, :k] = g[:k, :k]
        L[i] = k
        if (i + 1) % 10000 == 0:
            print(f"{i+1}/{n}", flush=True)

    np.save(out / "x_cache.npy", X)
    np.save(out / "g_cache.npy", G)
    np.save(out / "len_cache.npy", L)
    meta = {"n": int(n), "maxn": MAXN, "missing": int(missing),
            "x_bytes": int(X.nbytes), "g_bytes": int(G.nbytes)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

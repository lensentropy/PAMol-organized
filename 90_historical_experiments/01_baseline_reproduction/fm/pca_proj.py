"""Fit a PCA projection of the clean latent set, keeping the complement as noise.

The 512-d ChEMBL latent is effectively ~30-130 dimensional (top 8 dims = 81% of the
variance). Modelling the prior in that subspace keeps the generative model from wasting
capacity on the null space, where its errors show up as off-manifold samples.

The discarded directions are not thrown away: their per-component spread is stored so
sampling can add back a matching residual, instead of pretending the latent is k-dim.

    python pca_proj.py --k 128     -> proj_k128.npz
"""
import argparse
import json

import numpy as np

F = "/root/autodl-tmp/pamol_run_now/features/"
ROOT = "/root/autodl-tmp/work/fm/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--n", type=int, default=40000, help="rows used to fit the basis")
    args = ap.parse_args()

    y = np.load(F + "reenc_train_512.npy", mmap_mode="r")
    mask = np.load(F + "reenc_train_mask.npy")
    idx = np.flatnonzero(mask)
    idx = idx[np.random.default_rng(0).choice(len(idx), min(args.n, len(idx)), replace=False)]

    X = np.asarray(y[np.sort(idx)], np.float32)
    mean = X.mean(0)
    Xc = X - mean
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    ev = (s ** 2) / float((s ** 2).sum())
    comps = vt[: args.k].astype(np.float32)
    rest = vt[args.k:].astype(np.float32)

    proj = Xc @ comps.T
    res_rest = Xc @ rest.T
    rest_std = res_rest.std(0).astype(np.float32)

    out = ROOT + f"proj_k{args.k}.npz"
    np.savez(out, mean=mean, comps=comps, rest=rest, rest_std=rest_std, explained=ev[: args.k])
    meta = {"k": args.k, "rows_fit": int(len(X)),
            "explained_total": round(float(ev[: args.k].sum()), 5),
            "residual_norm_median": round(float(np.linalg.norm(Xc - proj @ comps, axis=1).mean()), 4),
            "proj_norm_median": round(float(np.linalg.norm(proj, axis=1).mean()), 4)}
    json.dump(meta, open(ROOT + f"proj_k{args.k}.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

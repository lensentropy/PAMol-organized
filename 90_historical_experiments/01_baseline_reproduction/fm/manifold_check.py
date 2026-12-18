"""Is a generated pool on the training manifold?

For each generated latent: distance to its nearest neighbour among real training latents.
Control: held-out real latents scored the same way. If the generated NN distance is much
larger than the control, the prior is producing off-manifold points, which is exactly what
shows up downstream as invalid SMILES after decoding.

    python manifold_check.py --pool pools/flow_hgnn [--pool pools/gauss_hgnn ...]
"""
import argparse
import json
import os

import numpy as np

F = "/root/autodl-tmp/pamol_run_now/features/"
NREF = 20000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", action="append", required=True)
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()

    y = np.load(F + "reenc_train_512.npy", mmap_mode="r")
    mask = np.load(F + "reenc_train_mask.npy")
    idx = np.flatnonzero(mask)
    rng = np.random.default_rng(0)
    ref_idx = rng.choice(idx, NREF, replace=False)
    ref = np.asarray(y[ref_idx], np.float32)
    held = np.asarray(y[rng.choice(np.setdiff1d(idx, ref_idx), args.n, replace=False)], np.float32)

    def nn_stats(a):
        d = np.linalg.norm(a[:, None, :] - ref[None, :, :], axis=-1)
        return np.median(d.min(1)), float(np.mean(d.min(1) < 5.0))

    h_med, h_frac = nn_stats(held)
    print(f"control (unseen real latents): nn_median={h_med:.2f}  frac_within_5={h_frac:.3f}")

    for p in args.pool:
        lat = np.load(p + "/latents.npy")
        if len(lat) > args.n:
            lat = lat[rng.choice(len(lat), args.n, replace=False)]
        g_med, g_frac = nn_stats(np.asarray(lat, np.float32))
        diag = f"{p}/diag.json"
        extra = {}
        if os.path.exists(diag):
            extra = json.loads(open(diag).read()).get("chem") or {}
        json.dump({"nn_median": float(g_med), "frac_within_5": float(g_frac), "control_nn_median": float(h_med),
                   "ratio": float(g_med / h_med)}, open(f"{p}/manifold.json", "w"), indent=1)
        print(f"{p.split('/')[-1]:22s} nn_median={g_med:6.2f}  frac_within_5={g_frac:.3f}  "
              f"ratio={g_med / h_med:4.2f}  "
              f"valid={extra.get('validity', float('nan')):.3f}  qed={extra.get('qed', float('nan')):.3f}")


if __name__ == "__main__":
    main()



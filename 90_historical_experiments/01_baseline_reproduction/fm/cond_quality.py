"""Does the pocket condition actually carry information about the ligand?

Any conditional generator is capped by this. Measured two ways, both cheap:

1. between-pocket spread of the condition vectors (if they are all the same, no model can use them)
2. a closed-form ridge regression condition -> ligand latent, scored by held-out R^2,
   against a shuffled-condition control (which must score ~0)

    python cond_quality.py
"""
import json

import numpy as np

F = "/root/autodl-tmp/pamol_run_now/features/"
ROOT = "/root/autodl-tmp/work/fm/"
N_TRAIN = 60000
N_VAL = 8000


def ridge_r2(Xtr, Ytr, Xva, Yva, lam=10.0):
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1), np.float32)])
    Xva = np.hstack([Xva, np.ones((len(Xva), 1), np.float32)])
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, Xtr.T @ Ytr)
    pred = Xva @ W
    ss_res = ((Yva - pred) ** 2).sum()
    ss_tot = ((Yva - Yva.mean(0)) ** 2).sum()
    return float(1 - ss_res / ss_tot)


def main():
    man = json.loads(open("/root/autodl-tmp/work/independent/manifest.json").read())
    rows = [int(e["tape_row"]) for e in man]
    y = np.load(F + "reenc_train_512.npy", mmap_mode="r")
    mask = np.load(F + "reenc_train_mask.npy")
    idx = np.flatnonzero(mask)[: N_TRAIN + N_VAL]
    Y = np.asarray(y[idx], np.float32)
    Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-6)
    ytr, yva = Y[:N_TRAIN], Y[N_TRAIN:]

    out = {}
    pairs = (("hgnn", "protein_hgnn_mcf_train.npy", "protein_hgnn_mcf_test.npy"),
             ("tape", "proteinbert_train_768.npy", "proteinbert_test_768.npy"))
    for name, ftr, fte in pairs:
        C = np.asarray(np.load(F + ftr, mmap_mode="r")[idx], np.float32)
        ctr_all, cva_all = C[:N_TRAIN], C[N_TRAIN:]
        mu, sd = ctr_all.mean(0), ctr_all.std(0) + 1e-6
        ctr, cva = (ctr_all - mu) / sd, (cva_all - mu) / sd

        rng = np.random.default_rng(0)
        perm = rng.permutation(N_VAL)
        r2 = ridge_r2(ctr, ytr, cva, yva)
        r2_shuf = ridge_r2(ctr, ytr, cva[perm], yva)

        te = np.asarray(np.load(F + fte, mmap_mode="r")[rows], np.float32)
        te = (te - mu) / sd
        cen = te - te.mean(0)
        cen /= np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9
        sim = cen @ cen.T
        off = sim[~np.eye(len(sim), dtype=bool)]

        out[name] = {
            "ridge_r2": round(r2, 4),
            "ridge_r2_shuffled": round(r2_shuf, 4),
            "test_between_pocket_cos": round(float(off.mean()), 4),
            "test_between_pocket_cos_min": round(float(off.min()), 4),
            "test_between_pocket_cos_max": round(float(off.max()), 4),
            "cond_dim_std_median": round(float(np.median(sd)), 3),
            "cond_dim_std_max": round(float(sd.max()), 3),
        }
        print(name, json.dumps(out[name], indent=1), flush=True)

    open(ROOT + "cond_quality.json", "w").write(json.dumps(out, indent=1))
    print("\n-> " + ROOT + "cond_quality.json")


if __name__ == "__main__":
    main()

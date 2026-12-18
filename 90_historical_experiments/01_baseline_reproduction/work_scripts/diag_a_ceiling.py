"""Diagnostic A: what is the predictability ceiling of the conditioning target?

Three questions, all answerable without training a big model:
  1. How much of c* is even *between-pocket* (predictable in principle) vs within-pocket noise?
  2. What can a closed-form ridge regression from pocket features to c* achieve?
  3. How do those compare with the trained HGNN+MCF (val cos 0.50)?

If ridge >= MLP, the model is already at the data ceiling and the ceiling is low -> data/feature limit.
If ridge >> MLP, the architecture or the training is the bottleneck.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")


def load(use_tape=True):
    ad = np.load(W / "adapter_data/train.npz")
    feat_row = ad["feat_row"]
    if use_tape:
        X = np.asarray(np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")[feat_row],
                       dtype=np.float32)
    else:
        X = ad["pocket"].astype(np.float32)
    Y = np.asarray(np.load(W / "inversion/c_star_train.npy", mmap_mode="r"), dtype=np.float32)
    err = np.load(W / "inversion/c_star_train_err.npy")
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    keys = np.array([r["pdb_path"].split("/")[0] for r in rows])
    return X, Y, err, keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ridge-lambda", type=float, default=10.0)
    ap.add_argument("--sub", type=int, default=30000, help="subsample rows for the closed-form solve")
    ap.add_argument("--out", default=str(W / "diag_a_ceiling.json"))
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    results = {}

    X, Y, err, keys = load(use_tape=True)
    n = len(err)
    keep = np.flatnonzero(err < np.quantile(err, 0.95))
    rng.shuffle(keep)
    cut = int(0.9 * len(keep))
    tr, va = keep[:cut], keep[cut:]

    # ---- 1. between-pocket vs within-pocket variance of c*
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    pocket_mean = np.zeros((len(uniq), Y.shape[1]), dtype=np.float64)
    np.add.at(pocket_mean, inv, Y)
    pocket_mean /= cnt[:, None]
    resid = Y - pocket_mean[inv]
    L = Y.shape[1]
    total_var = float(np.mean(Y.var(axis=0)))
    # law of total variance: total = pooled within + size-weighted variance of group means
    within_pooled = np.sum([cnt[g] * resid[inv == g].var(axis=0) for g in range(len(uniq))], axis=0) / len(Y)
    gm = pocket_mean
    wmean = (cnt[:, None] * gm).sum(0) / len(Y)
    between_w = (cnt[:, None] * (gm - wmean) ** 2).sum(0) / len(Y)
    within_var = float(within_pooled.mean())
    between_var = float(between_w.mean())
    results["variance"] = {
        "mean_total_var_per_dim": total_var,
        "mean_within_pocket_var_per_dim": within_var,
        "mean_between_pocket_var_per_dim": between_var,
        "between_fraction": between_var / max(total_var, 1e-12),
    }
    print(f"[variance] total {total_var:.3f} | between-pocket {between_var:.3f} "
          f"({between_var / max(total_var, 1e-12):.1%}) | within-pocket {within_var:.3f}")
    print("   -> 只有 between 部分能被口袋特征预测；within 部分是同一口袋内不同配体的差异，"
          "任何 pocket-only 模型都学不到")

    # ---- 2. baselines and ridge
    def cos_eval(P, T):
        P, T = np.asarray(P, np.float64), np.asarray(T, np.float64)
        num = (P * T).sum(1)
        den = np.linalg.norm(P, axis=1) * np.linalg.norm(T, axis=1) + 1e-9
        return float(np.mean(num / den))

    mu_tr = Y[tr].mean(0)                      # mean predictor
    base_cos = cos_eval(np.tile(mu_tr, (len(va), 1)), Y[va])
    results["mean_predictor_cos"] = base_cos
    print(f"[baseline] predict train-mean c*: cos {base_cos:+.3f}")

    for name, Xs in (("tape768", X), ("cache768", load(use_tape=False)[0])):
        Xtr, Xva = Xs[tr], Xs[va]
        xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr_n = (Xtr - xm) / xs
        Xva_n = (Xva - xm) / xs
        # closed-form ridge on a subsample (d=768, k=512 -> 393M params, solve via SVD)
        idx = np.random.RandomState(0).choice(len(Xtr_n), size=min(args.sub, len(Xtr_n)), replace=False)
        A = Xtr_n[idx]
        B = Y[tr][idx]
        A1 = np.hstack([A, np.ones((len(A), 1), dtype=np.float32)])
        G = A1.T @ A1 + args.ridge_lambda * np.eye(A1.shape[1], dtype=np.float32)
        Wt = np.linalg.solve(G, A1.T @ B)
        pred = np.hstack([Xva_n, np.ones((len(Xva_n), 1), dtype=np.float32)]) @ Wt
        c = cos_eval(pred, Y[va])
        results[f"ridge_{name}_cos"] = c
        # R^2 on the between-pocket component
        r2 = 1 - float(np.mean((pred - Y[va]) ** 2)) / float(np.mean((Y[va] - Y[va].mean(0)) ** 2))
        results[f"ridge_{name}_r2"] = r2
        print(f"[ridge {name}] lambda={args.ridge_lambda} | val cos {c:+.3f} | val R2 {r2:+.4f}")

    # ---- 3. same for ligand properties (HA / LogP / QED) from pocket features
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    P = np.zeros((len(rows), 3), dtype=np.float32)
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r["smiles"])
        if m is not None:
            P[i] = [m.GetNumHeavyAtoms(), Descriptors.MolLogP(m), QED.qed(m)]
    Xtr, Xva = X[tr], X[va]
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-6
    A1 = np.hstack([(Xtr - xm) / xs, np.ones((len(Xtr), 1), dtype=np.float32)])
    G = A1.T @ A1 + args.ridge_lambda * np.eye(A1.shape[1], dtype=np.float32)
    Wt = np.linalg.solve(G, A1.T @ P[tr])
    pred = np.hstack([(Xva - xm) / xs, np.ones((len(Xva), 1), dtype=np.float32)]) @ Wt
    for j, nm in enumerate(("HA", "LogP", "QED")):
        r = float(np.corrcoef(pred[:, j], P[va][:, j])[0, 1])
        results[f"ridge_prop_{nm}_pearson"] = r
        print(f"[ridge property] {nm:<4} val Pearson {r:+.3f}")

    (Path(args.out)).write_text(json.dumps(results, indent=1))
    print("\nsaved", args.out)
    print("\n判定方法：")
    print("  ridge_cos >= 0.5 且 接近 MLP 的 0.50 -> 模型已到数据上限，瓶颈在特征/数据")
    print("  ridge_cos >> 0.50 -> 架构或训练没把可预测性学出来")


if __name__ == "__main__":
    main()

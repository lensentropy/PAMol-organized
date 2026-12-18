#!/usr/bin/env python3
"""D3/D5: real-vs-decoded reconstruction and latent distribution diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, QED, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def tanimoto(a, b):
    if a is None or b is None:
        return None
    return float(DataStructs.TanimotoSimilarity(MORGAN.GetFingerprint(a), MORGAN.GetFingerprint(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoded", required=True)
    ap.add_argument("--attempts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real-latents", default="")
    ap.add_argument("--gen-latents", default="")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dec = pd.read_csv(args.decoded)
    att = pd.read_csv(args.attempts)
    att = att.reset_index(drop=True); att["idx"] = np.arange(len(att))
    df = att.merge(dec[["idx", "smiles", "valid"]], on="idx", how="left")
    recs = []
    for r in df.itertuples(index=False):
        ref = canon(getattr(r, "ref_smiles", ""))
        got = canon(r.smiles) if bool(r.valid) else None
        if ref is None:
            continue
        if got is None:
            recs.append(dict(valid=False, exact=False, tanimoto=np.nan,
                             qed_ref=np.nan, qed_gen=np.nan, logp_ref=np.nan, logp_gen=np.nan))
            continue
        mr, mg = Chem.MolFromSmiles(ref), Chem.MolFromSmiles(got)
        recs.append(dict(valid=True, exact=bool(ref == got), tanimoto=tanimoto(mr, mg),
                         qed_ref=float(QED.qed(mr)), qed_gen=float(QED.qed(mg)),
                         logp_ref=float(Crippen.MolLogP(mr)), logp_gen=float(Crippen.MolLogP(mg))))
    r = pd.DataFrame(recs)
    r.to_csv(out / "reconstruction.csv", index=False)
    summary = {
        "n": int(len(r)), "validity": float(r["valid"].mean()),
        "exact_reconstruction": float(r["exact"].mean()),
        "tanimoto_mean": float(r["tanimoto"].mean()) if r["tanimoto"].notna().any() else None,
        "qed_abs_delta": float((r["qed_gen"] - r["qed_ref"]).abs().mean()) if r["qed_ref"].notna().any() else None,
        "logp_abs_delta": float((r["logp_gen"] - r["logp_ref"]).abs().mean()) if r["logp_ref"].notna().any() else None,
    }
    if args.real_latents and args.gen_latents:
        real = np.load(args.real_latents).reshape(-1, 512)
        gen = np.load(args.gen_latents).reshape(-1, 512)
        real = real[np.isfinite(real).all(1)]
        gen = gen[np.isfinite(gen).all(1)]
        def stats(x):
            return dict(mean=x.mean(0), std=x.std(0), cov=np.cov(x, rowvar=False))
        sr, sg = stats(real), stats(gen)
        # linear-time MMD with a fixed real median bandwidth
        idx = np.random.default_rng(0).choice(len(real), min(512, len(real)), replace=False)
        z = real[idx].astype(np.float64)
        bw = float(np.median(((z[:, None] - z[None]) ** 2).sum(-1)[np.triu_indices(len(z), 1)])) + 1e-6
        def k(a, b):
            return np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / bw)
        g = gen[np.random.default_rng(1).choice(len(gen), min(512, len(gen)), replace=False)].astype(np.float64)
        r = real[np.random.default_rng(2).choice(len(real), min(512, len(real)), replace=False)].astype(np.float64)
        summary.update({
            "mmd2": float(k(g, g).mean() + k(r, r).mean() - 2 * k(g, r).mean()),
            "mean_l2": float(np.linalg.norm(sg["mean"] - sr["mean"])),
            "std_l2": float(np.linalg.norm(sg["std"] - sr["std"])),
            "cov_fro": float(np.linalg.norm(sg["cov"] - sr["cov"])),
            "cov_trace_ratio": float(np.trace(sg["cov"]) / max(np.trace(sr["cov"]), 1e-9)),
            "gen_norm_mean": float(np.linalg.norm(gen, axis=1).mean()),
            "real_norm_mean": float(np.linalg.norm(real, axis=1).mean()),
        })
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

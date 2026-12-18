"""Docking-free diagnostics for one sampled pool.

    python diagnose.py --pool pools/flow_hgnn --out pools/flow_hgnn/diag.json

Reports three things per pool, all computed against the 47 test pockets:

1. chemistry      - validity / uniqueness / QED / internal diversity (from decoded SMILES)
2. conditioning   - is a sample closer to its own pocket's ligand latent than to another
                    pocket's?  ratio = d(own) / d(random);  < 1 means the pocket is used
3. collapse       - within-pocket spread vs between-pocket spread of the generated latents

Nothing here needs docking, so the whole ablation grid can be screened in minutes and
only the survivors go to qvina.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED

RDLogger.DisableLog("rdApp.*")
F = Path("/root/autodl-tmp/pamol_run_now/features")
MAN = Path("/root/autodl-tmp/work/independent/manifest.json")


def chem_metrics(smiles, ids):
    mols = [Chem.MolFromSmiles(s) if s else None for s in smiles]
    valid = [m for m in mols if m is not None]
    canon = [Chem.MolToSmiles(m) for m in valid]
    divs = []
    for pid in np.unique(ids):
        sel = [mols[i] for i in np.flatnonzero(ids == pid) if mols[i] is not None]
        sel = list({Chem.MolToSmiles(m): m for m in sel}.values())
        if len(sel) < 2:
            continue
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in sel]
        sims = [DataStructs.TanimotoSimilarity(fps[a], fps[b])
                for a in range(len(fps)) for b in range(a + 1, len(fps))]
        divs.append(1 - float(np.mean(sims)))
    return {
        "n": len(smiles),
        "validity": round(len(valid) / max(len(smiles), 1), 4),
        "unique_ratio": round(len(set(canon)) / max(len(smiles), 1), 4),
        "diversity": round(float(np.mean(divs)) if divs else 0.0, 4),
        "qed": round(float(np.mean([QED.qed(m) for m in valid])) if valid else 0.0, 4),
        "logp": round(float(np.mean([Descriptors.MolLogP(m) for m in valid])) if valid else 0.0, 3),
        "ha_median": float(np.median([m.GetNumHeavyAtoms() for m in valid])) if valid else 0.0,
    }


def pocket_anova(gen):
    """Fraction of total latent variance that lives between pocket centroids.

    If the model ignores the condition every pocket has the same mean and this is ~0
    (exactly 1/n_pockets for finite samples); a model that uses the pocket pushes it up.
    """
    flat = gen.reshape(-1, gen.shape[-1])
    grand = flat.mean(0)
    between = ((gen.mean(1) - grand) ** 2).sum() * gen.shape[1]
    total = ((flat - grand) ** 2).sum()
    return float(between / (total + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    p = Path(args.pool)
    lat = np.load(p / "latents.npy")
    ids = np.load(p / "pocket_index.npy")
    keys = json.loads((p / "keys.json").read_text())
    metas = json.loads((MAN).read_text())
    rows = [int(e["tape_row"]) for e in metas]

    ref = np.load(F / "reenc_test_512.npy")[rows]
    ref_mask = np.load(F / "reenc_test_mask.npy")[rows]
    gen = lat.reshape(len(np.unique(ids)), -1, lat.shape[-1]).astype(np.float64)

    rng = np.random.default_rng(args.seed)
    d_own, d_rand, within, between = [], [], [], []
    for i in range(len(gen)):
        g = gen[i]
        if not ref_mask[i]:
            continue
        d_own.append(np.linalg.norm(g - ref[i], axis=1).mean())
        j = (i + 1 + rng.integers(0, len(gen) - 1)) % len(gen)
        d_rand.append(np.linalg.norm(g - ref[j], axis=1).mean())
        if len(g) > 1:
            within.append(np.linalg.norm(g[:, None] - g[None], axis=-1).mean())
        between.append(np.linalg.norm(g.mean(0) - gen.mean(1).mean(0)))

    out = {"pool": str(p), "head": json.loads((p / "meta.json").read_text()).get("head"),
           "cond": json.loads((p / "meta.json").read_text()).get("cond"),
           "pockets": int(len(gen)), "molecules": int(len(lat))}
    sp = p / "smiles.json"
    if sp.exists():
        out["chem"] = chem_metrics(json.loads(sp.read_text()), ids)
    out["latent"] = {
        "d_own": round(float(np.mean(d_own)), 4),
        "d_rand": round(float(np.mean(d_rand)), 4),
        "cond_ratio": round(float(np.mean(d_own) / np.mean(d_rand)), 4),
        "within_spread": round(float(np.mean(within)), 4),
        "norm_mean": round(float(np.linalg.norm(lat, axis=1).mean()), 3),
        "pocket_anova": round(pocket_anova(gen), 4),
    }
    text = json.dumps(out, indent=1)
    (Path(args.out) if args.out else p / "diag.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

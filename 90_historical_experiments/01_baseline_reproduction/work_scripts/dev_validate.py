"""Quick-validation metrics on the held-out dev pockets (TF/decoder side).

Input: a directory with latents.npy (N x 512) + pocket_index.npy, plus the real ligand latents of
the same pockets. Output: one JSON with the protocol's quick-validation block:
  validity, uniqueness, diversity, QED, SA, latent MMD to the real ligand latents,
  condition matching (corr of generated heavy-atom count vs the pocket's reference size),
  mode-collapse indicators (unique ratio, effective rank of the latent covariance).
"""
import argparse
import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED

RDLogger.DisableLog("rdApp.*")
REPO = "/root/autodl-tmp/work/official/PAMol"
import sys

sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"


def decode_all(model, lat):
    out = []
    for i in range(0, len(lat), 256):
        chunk = lat[i:i + 256]
        if len(chunk) < 256:
            pad = np.repeat(chunk[-1:], 256 - len(chunk), axis=0)
            got, _ = model.predict_batch(np.concatenate([chunk, pad], axis=0), temp=0.0)
            out.extend(got[:len(lat) - i])
        else:
            got, _ = model.predict_batch(chunk, temp=0.0)
            out.extend(got)
    return out[:len(lat)]


def mmd_rbf(a, b, n=512, gamma=None):
    """squared RBF MMD between two latent sets (subsampled for speed)"""
    rng = np.random.default_rng(0)
    a = a[rng.choice(len(a), size=min(n, len(a)), replace=False)]
    b = b[rng.choice(len(b), size=min(n, len(b)), replace=False)]
    allv = np.vstack([a, b])
    if gamma is None:
        d2 = ((allv[:, None, :] - allv[None, :, :]) ** 2).mean()
        gamma = 1.0 / (d2 + 1e-9)
    def k(x, y):
        d = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
        return np.exp(-gamma * d)
    return float(k(a, a).mean() + k(b, b).mean() - 2 * k(a, b).mean())


def effective_rank(x):
    x = x - x.mean(0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    p = s ** 2 / (s ** 2).sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--real-latents", required=True, help="npy of real ligand latents for these pockets")
    ap.add_argument("--ref-size", required=True, help="json {pocket_index: reference HA}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = Path(args.dir)
    lat = np.load(d / "latents.npy")
    ids = np.load(d / "pocket_index.npy")
    if lat.ndim == 2:
        lat = lat[:, None, :]
    lat2 = lat.reshape(len(lat), -1)

    model = ddc.DDC(model_name=MODEL)
    smis = decode_all(model, lat.astype(np.float32))

    # persist the decoded SMILES so the docking step (torch/CLI env, no TensorFlow) can reuse them
    (Path(args.dir) / "smiles.json").write_text(json.dumps(smis))
    mols = [Chem.MolFromSmiles(s) if s else None for s in smis]
    valid_mols = [m for m in mols if m is not None]
    validity = len(valid_mols) / max(len(smis), 1)
    canonical = [Chem.MolToSmiles(m) for m in valid_mols]
    uniqueness = len(set(canonical)) / max(len(canonical), 1)

    # per-pocket diversity (1 - mean pairwise Tanimoto)
    divs = []
    for pid in np.unique(ids):
        sel = [mols[i] for i in np.flatnonzero(ids == pid) if mols[i] is not None]
        if len(sel) < 2:
            continue
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) for m in sel]
        sims = [DataStructs.TanimotoSimilarity(fps[a], fps[b])
                for a in range(len(fps)) for b in range(a + 1, len(fps))]
        divs.append(1 - float(np.mean(sims)))

    qeds = [QED.qed(m) for m in valid_mols]
    from rdkit.Chem import RDConfig
    import importlib.util
    spec = importlib.util.spec_from_file_location("sa", os.path.join(RDConfig.RDContribDir, "SA_Score", "sascorer.py"))
    sa = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.join(RDConfig.RDContribDir, "SA_Score"))
    spec.loader.exec_module(sa)
    sas = [sa.calculateScore(m) for m in valid_mols]

    real = np.load(args.real_latents)
    if real.ndim == 2:
        real = real[:, None, :]
    mmd = mmd_rbf(lat2, real.reshape(len(real), -1))

    ref = json.load(open(args.ref_size))
    xs, ys = [], []
    for pid in np.unique(ids):
        sel = [mols[i] for i in np.flatnonzero(ids == pid) if mols[i] is not None]
        if not sel or str(int(pid)) not in ref:
            continue
        xs.append(float(np.median([m.GetNumHeavyAtoms() for m in sel])))
        ys.append(float(ref[str(int(pid))]))
    cond_corr = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 and np.std(xs) > 0 and np.std(ys) > 0 else 0.0

    out = {"n": int(len(smis)), "validity": round(validity, 4),
           "uniqueness": round(uniqueness, 4),
           "diversity": round(float(np.mean(divs)) if divs else 0.0, 4),
           "qed": round(float(np.mean(qeds)) if qeds else 0.0, 4),
           "sa": round(float(np.mean(sas)) if sas else 0.0, 4),
           "latent_mmd": round(mmd, 4),
           "cond_match_corr": round(cond_corr, 4),
           "unique_ratio": round(len(set(canonical)) / max(len(smis), 1), 4),
           "latent_eff_rank": round(effective_rank(lat2), 2),
           "ha_median": float(np.median([m.GetNumHeavyAtoms() for m in valid_mols])) if valid_mols else 0.0}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()


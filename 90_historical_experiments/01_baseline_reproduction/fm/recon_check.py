"""Does the PCA-128 projection itself damage the latent when we map back?

If reconstructing a real latent through proj_k128 (plus residual noise) still decodes to the
same molecule, then the sampling pipeline is sound and the quality gap is the model's fault.
If it decays, the projection is the culprit and the model is being blamed unfairly.

    python recon_check.py
"""
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from ddc_pub import ddc_v3 as ddc  # noqa: E402

F = "/root/autodl-tmp/pamol_run_now/features/"
MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
N = 192
BS = 256


def main():
    y = np.load(F + "reenc_train_512.npy", mmap_mode="r")
    mask = np.load(F + "reenc_train_mask.npy")
    idx = np.flatnonzero(mask)[-N:]
    X = np.asarray(y[idx], np.float32)

    pj = np.load("/root/autodl-tmp/work/fm/proj_k128.npz")
    mean, comps, rest, rest_std = pj["mean"], pj["comps"], pj["rest"], pj["rest_std"]
    Z = (X - mean) @ comps.T
    rec = Z @ comps + mean
    rng = np.random.default_rng(0)
    eps = rng.standard_normal((N, rest.shape[0])).astype(np.float32)
    rec_noisy = rec + (eps * rest_std) @ rest
    only = mean + Z @ comps                      # no residual at all

    model = ddc.DDC(model_name=MODEL)

    def decode(A):
        out = []
        for i in range(0, len(A), BS):
            ch = A[i:i + BS]
            if len(ch) < BS:
                ch = np.concatenate([ch, np.repeat(ch[-1:], BS - len(ch), 0)], 0)
            got = model.predict_batch(ch.astype(np.float32), temp=0.0)
            got = got[0] if got is not None else [None] * BS
            out.extend(got[: min(BS, len(A) - i)])
        return out

    res = {}
    for name, A in (("original", X), ("pca128+resid", rec_noisy), ("pca128_only", only)):
        s = decode(A)
        mols = [Chem.MolFromSmiles(x) if x else None for x in s]
        val = [m for m in mols if m is not None]
        ha = [m.GetNumHeavyAtoms() for m in val]
        qed = [QED.qed(m) for m in val]
        res[name] = {
            "validity": round(len(val) / N, 4),
            "qed": round(float(np.mean(qed)), 4) if qed else 0.0,
            "ha_median": float(np.median(ha)) if ha else 0.0,
            "ha_mean": round(float(np.mean(ha)), 2) if ha else 0.0,
        }
        print(name, json.dumps(res[name]), flush=True)

    json.dump(res, open("/root/autodl-tmp/work/fm/recon_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()

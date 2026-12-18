"""Noise-matched control: how good can a decoded latent be, given a known distance from the manifold?

Takes real held-out latents, adds Gaussian noise of increasing size, decodes, and reports
validity / heavy-atom count together with the resulting nearest-neighbour distance. This separates
"the model's distribution is wrong" from "any latent 10 units off the manifold decodes this badly".

    python noise_match.py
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
N, BS, NREF = 192, 256, 20000


def main():
    y = np.load(F + "reenc_train_512.npy", mmap_mode="r")
    mask = np.load(F + "reenc_train_mask.npy")
    idx = np.flatnonzero(mask)
    rng = np.random.default_rng(0)
    ref = np.asarray(y[rng.choice(idx, NREF, replace=False)], np.float32)
    held = np.asarray(y[rng.choice(np.setdiff1d(idx, rng.choice(idx, NREF, replace=False)), N,
                                   replace=False)], np.float32)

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

    rows = []
    for s in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        A = held + s * rng.standard_normal(held.shape).astype(np.float32)
        d = np.linalg.norm(A[:, None, :] - ref[None, :, :], axis=-1).min(1)
        smi = decode(A)
        mols = [Chem.MolFromSmiles(x) if x else None for x in smi]
        val = [m for m in mols if m is not None]
        rows.append({
            "noise": s,
            "nn_median": round(float(np.median(d)), 2),
            "validity": round(len(val) / N, 4),
            "ha_median": float(np.median([m.GetNumHeavyAtoms() for m in val])) if val else 0,
            "qed": round(float(np.mean([QED.qed(m) for m in val])), 3) if val else 0,
        })
        print(json.dumps(rows[-1]), flush=True)

    json.dump(rows, open("/root/autodl-tmp/work/fm/noise_match.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Is the generated latent only wrong in *magnitude*?

Every prior so far produces samples whose norm is ~21.5 while the training latents are ~25.8,
and they decode to HA~13 instead of HA~23. If rescaling the radius (keeping the direction)
recovers the heavy-atom count, then the model gets the direction right and merely shrinks
toward the mean - which is a calibration problem, not a modelling dead end.

    python rescale_check.py --pool pools/res_ot
"""
import argparse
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
BS = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    args = ap.parse_args()

    lat = np.load(args.pool + "/latents.npy").astype(np.float32)
    y = np.load(F + "reenc_train_512.npy", mmap_mode="r")
    m = np.load(F + "reenc_train_mask.npy")
    real = np.asarray(y[np.flatnonzero(m)[:20000]], np.float32)
    rn = np.linalg.norm(real, axis=1)
    gn = np.linalg.norm(lat, axis=1)
    print(f"real |x| mean {rn.mean():.2f}  generated |x| mean {gn.mean():.2f}")

    rng = np.random.default_rng(0)
    variants = {
        "raw": lat,
        "scale_to_mean": lat * (rn.mean() / max(gn.mean(), 1e-6)),
        "resample_norm": lat * (rng.choice(rn, len(lat))[:, None] / np.maximum(gn[:, None], 1e-6)),
    }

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
    for name, A in variants.items():
        smi = decode(A)
        mols = [Chem.MolFromSmiles(s) if s else None for s in smi]
        val = [mm for mm in mols if mm is not None]
        res[name] = {
            "validity": round(len(val) / len(A), 4),
            "ha_median": float(np.median([mm.GetNumHeavyAtoms() for mm in val])) if val else 0,
            "ha_mean": round(float(np.mean([mm.GetNumHeavyAtoms() for mm in val])), 2) if val else 0,
            "qed": round(float(np.mean([QED.qed(mm) for mm in val])), 3) if val else 0,
        }
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(args.pool + "/rescale.json", "w"), indent=1)


if __name__ == "__main__":
    main()

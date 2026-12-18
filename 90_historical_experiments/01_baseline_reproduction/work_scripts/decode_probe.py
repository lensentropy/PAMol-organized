"""Stage B: decode latent .npy files with the official ChEMBL DDC and score them."""
import argparse
import glob
import json
import os
from pathlib import Path
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors

RDLogger.DisableLog("rdApp.*")
REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"


def decode_all(model, latents, temp=0.0):
    out = []
    n = len(latents)
    i = 0
    while i < n:
        chunk = latents[i:i + 256]
        if len(chunk) < 256:
            pad = np.repeat(chunk[-1:], 256 - len(chunk), axis=0)
            got, _ = model.predict_batch(np.concatenate([chunk, pad], axis=0), temp=temp)
            out.extend(got[:n - i])
        else:
            got, _ = model.predict_batch(chunk, temp=temp)
            out.extend(got)
        i += 256
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/root/autodl-tmp/work/gen_probe")
    ap.add_argument("--temp", type=float, default=0.0)
    args = ap.parse_args()

    model = ddc.DDC(model_name=MODEL)
    results = {}
    for path in sorted(glob.glob(os.path.join(args.dir, "*.npy"))):
        name = Path(path).stem
        lat = np.load(path)
        if lat.ndim == 2:
            lat = lat[:, None, :]
        lat = lat.astype(np.float32)
        smiles = decode_all(model, lat, args.temp)
        valid, qeds, has, uniq = [], [], [], set()
        for s in smiles:
            m = Chem.MolFromSmiles(s) if s else None
            if m is None:
                continue
            valid.append(s)
            qeds.append(QED.qed(m))
            has.append(m.GetNumHeavyAtoms())
            uniq.add(Chem.MolToSmiles(m))
        n = len(smiles)
        results[name] = dict(
            n=n, valid=len(valid), validity=round(len(valid) / n, 4),
            unique=len(uniq), qed_mean=round(float(np.mean(qeds)), 4) if qeds else None,
            ha_median=float(np.median(has)) if has else None,
            logp_mean=round(float(np.mean([Descriptors.MolLogP(Chem.MolFromSmiles(s)) for s in valid])), 3) if valid else None,
        )
        print(name, results[name], flush=True)

    Path(args.dir, "decode_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

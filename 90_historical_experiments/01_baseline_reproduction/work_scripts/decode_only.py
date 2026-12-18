"""Decode a latent set to SMILES and report generation-level metrics (no references needed)."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, RDConfig

RDLogger.DisableLog("rdApp.*")
REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = Path(args.dir)
    lat = np.load(d / "latents.npy").reshape(len(np.load(d / "latents.npy")), -1)
    ids = np.load(d / "pocket_index.npy")
    model = ddc.DDC(model_name=MODEL)
    smis = []
    for i in range(0, len(lat), 256):
        chunk = lat[i:i + 256].astype(np.float32)
        if len(chunk) < 256:
            pad = np.repeat(chunk[-1:], 256 - len(chunk), axis=0)
            got, _ = model.predict_batch(np.concatenate([chunk, pad], axis=0), temp=0.0)
            smis.extend(got[:len(lat) - i])
        else:
            got, _ = model.predict_batch(chunk, temp=0.0)
            smis.extend(got)
        print(f"{min(i+256, len(lat))}/{len(lat)}", flush=True)
    (d / "smiles.json").write_text(json.dumps(smis))

    mols = [Chem.MolFromSmiles(s) if s else None for s in smis]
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
    out = {"n": len(smis), "validity": round(len(valid) / max(len(smis), 1), 4),
           "unique_ratio": round(len(set(canon)) / max(len(smis), 1), 4),
           "diversity": round(float(np.mean(divs)) if divs else 0.0, 4),
           "qed": round(float(np.mean([QED.qed(m) for m in valid])) if valid else 0.0, 4),
           "logp": round(float(np.mean([Descriptors.MolLogP(m) for m in valid])) if valid else 0.0, 3),
           "ha_median": float(np.median([m.GetNumHeavyAtoms() for m in valid])) if valid else 0.0}
    (d / ("metrics.json" if not args.out else args.out)).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

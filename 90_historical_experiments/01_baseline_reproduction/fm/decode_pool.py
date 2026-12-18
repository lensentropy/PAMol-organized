"""Decode a pool to SMILES, tolerating decoder failures.

The project's decode_only.py dies when DDC's predict_batch returns None for a chunk (it does
for some out-of-range latent batches). This version marks those molecules invalid and keeps
going, which is what we want when comparing priors of differing quality.

    python decode_pool.py --dir pools/pca128_flow_hgnn
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from ddc_pub import ddc_v3 as ddc  # noqa: E402

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
BS = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    d = Path(args.dir)
    lat = np.load(d / "latents.npy").reshape(len(np.load(d / "latents.npy")), -1).astype(np.float32)
    ids = np.load(d / "pocket_index.npy")
    model = ddc.DDC(model_name=MODEL)

    smis = []
    for i in range(0, len(lat), BS):
        chunk = lat[i:i + BS]
        pad = BS - len(chunk)
        if pad:
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], pad, 0)], 0)
        out = model.predict_batch(chunk, temp=0.0)
        got = out[0] if out is not None else [None] * BS
        smis.extend(got[: min(BS, len(lat) - i)])
        print(f"{min(i + BS, len(lat))}/{len(lat)}", flush=True)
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
    (d / "metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Rebuild training latents in the space the frozen decoder can actually represent.

Why: the ChEMBL heteroencoder charset is 32 characters and contains no '@', 'P', '/', '\\'.
57.6% of staging_train SMILES use one of those, so their stored latents are garbage
(measured: 0% exact reconstruction, |x| p99 = 2550 vs 34 for clean rows).

The decoder can never emit stereochemistry, so the right fix is to align the *data* with the
*decoder*: strip stereochemistry, keep only molecules whose canonical SMILES stays inside the
charset, and re-encode the survivors with the same frozen encoder.

Outputs (staging row order preserved):
    features/reenc_train_512.npy   (N, 512) float32, zeros where unusable
    features/reenc_train_mask.npy  (N,) bool
    features/reenc_train_meta.json stats + round-trip verification
"""
import csv
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from ddc_pub import ddc_v3 as ddc  # noqa: E402

F = "/root/autodl-tmp/pamol_run_now/features/"
STAGING = "/root/autodl-tmp/pamol_run_now/audit/staging_train.csv"
MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
BS = 256
VERIFY = 48


def prep(smi, charset):
    """Strip stereo, canonicalise, and reject anything the decoder cannot spell."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, "unparsable"
    Chem.RemoveStereochemistry(m)  # in-place, returns None
    s = Chem.MolToSmiles(m)
    if any(c not in charset for c in s):
        return None, "off_charset"
    if len(s) > 138:
        return None, "too_long"
    return s, "ok"


def main():
    model = ddc.DDC(model_name=MODEL)
    cs = set(model.charset)
    rows = list(csv.DictReader(open(STAGING)))
    n = len(rows)
    print(f"staging rows: {n}", flush=True)

    smiles = [None] * n
    stats = {"ok": 0, "off_charset": 0, "too_long": 0, "unparsable": 0}
    for i, r in enumerate(rows):
        s, why = prep(r["smiles"], cs)
        stats[why] += 1
        if s is not None:
            smiles[i] = s
        if (i + 1) % 25000 == 0:
            print(f"  prep {i+1}/{n} {stats}", flush=True)
    print("prep:", stats, flush=True)

    idx = [i for i, s in enumerate(smiles) if s is not None]
    lat = np.zeros((n, 512), np.float32)
    print(f"encoding {len(idx)} molecules ...", flush=True)
    for b in range(0, len(idx), BS):
        chunk = idx[b:b + BS]
        smis = [smiles[i] for i in chunk]
        if len(smis) < BS:
            smis += [smis[-1]] * (BS - len(smis))
        mols = [Chem.rdchem.Mol.ToBinary(Chem.MolFromSmiles(s)) for s in smis]
        ohe = model.vectorize(mols)
        z = np.asarray(model.transform(ohe), np.float32).reshape(len(smis), -1)
        for j, i in enumerate(chunk):
            lat[i] = z[j]
        if (b // BS + 1) % 40 == 0:
            print(f"  encoded {min(b+BS, len(idx))}/{len(idx)}", flush=True)

    mask = np.zeros(n, bool)
    mask[idx] = True
    np.save(F + "reenc_train_512.npy", lat)
    np.save(F + "reenc_train_mask.npy", mask)

    # round-trip check: decode the fresh latents back to SMILES
    probe = idx[:: max(1, len(idx) // VERIFY)][:VERIFY]
    X = lat[probe]
    pad = np.repeat(X[-1:], BS - len(X), 0) if len(X) < BS else X[:0]
    dec, _ = model.predict_batch(np.concatenate([X, pad]).astype(np.float32), temp=0.0)
    exact = sum(Chem.MolToSmiles(Chem.MolFromSmiles(d)) == smiles[i]
                for d, i in zip(dec[:len(probe)], probe) if d and Chem.MolFromSmiles(d))
    valid = sum(1 for d in dec[:len(probe)] if d and Chem.MolFromSmiles(d))
    meta = {"rows": n, "usable": int(mask.sum()), "usable_frac": round(float(mask.mean()), 4),
            "prep_stats": stats, "verify_n": len(probe),
            "verify_valid": valid, "verify_exact": int(exact),
            "note": "stereochemistry stripped to match decoder charset; same frozen encoder"}
    json.dump(meta, open(F + "reenc_train_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()

"""Encode the 47 test pockets' reference ligands into the same (rebuilt) latent space.

Used by diagnose.py as the "what should this pocket get" anchor: a prior that actually
uses the pocket condition should put its samples closer to the pocket's own ligand than
to another pocket's ligand.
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
STAGING = "/root/autodl-tmp/pamol_run_now/audit/staging_test.csv"
MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
BS = 256


def main():
    model = ddc.DDC(model_name=MODEL)
    cs = set(model.charset)
    rows = list(csv.DictReader(open(STAGING)))
    n = len(rows)
    smiles, mask = [None] * n, np.zeros(n, bool)
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r["smiles"]) if r.get("smiles") else None
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        s = Chem.MolToSmiles(m)
        if any(c not in cs for c in s) or len(s) > 138:
            continue
        smiles[i], mask[i] = s, True

    idx = [i for i in range(n) if mask[i]]
    lat = np.zeros((n, 512), np.float32)
    for b in range(0, len(idx), BS):
        chunk = idx[b:b + BS]
        smis = [smiles[i] for i in chunk] + [smiles[chunk[-1]]] * (BS - len(chunk))
        mols = [Chem.rdchem.Mol.ToBinary(Chem.MolFromSmiles(s)) for s in smis]
        z = np.asarray(model.transform(model.vectorize(mols)), np.float32).reshape(len(smis), -1)
        for j, i in enumerate(chunk):
            lat[i] = z[j]

    np.save(F + "reenc_test_512.npy", lat)
    np.save(F + "reenc_test_mask.npy", mask)
    json.dump({"rows": n, "usable": int(mask.sum()),
               "usable_frac": round(float(mask.mean()), 4)},
              open(F + "reenc_test_meta.json", "w"), indent=1)
    print(f"encoded {int(mask.sum())}/{n} test ligands -> {F}reenc_test_512.npy")


if __name__ == "__main__":
    main()

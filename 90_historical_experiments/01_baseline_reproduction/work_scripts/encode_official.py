"""R0: rebuild the ligand latent bank in the *official* ChEMBL DDC space.

Encodes the official 53,268 train + 47 test ligands with the released encoder, saving latents,
per-row validity and a manifest with content hashes. This replaces the private latent bank
(ddc_chembl_train_512.npy) that decoded at only 68%.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
OUT = Path("/root/autodl-tmp/work/official_space")
CHUNK = 2048


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
            if limit and fh.tell() > limit:
                break
    return h.hexdigest()


def encode_csv(model, csv_path, label):
    rows = list(csv.DictReader(open(csv_path)))
    n = len(rows)
    latents = None
    valid = np.zeros(n, dtype=bool)
    done = 0
    for start in range(0, n, CHUNK):
        block = rows[start:start + CHUNK]
        mols, ok = [], []
        for r in block:
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None:
                ok.append(False)
                mols.append(Chem.MolFromSmiles("C"))
            else:
                ok.append(True)
                mols.append(Chem.Mol.ToBinary(m))
        lat = np.asarray(model.transform(model.vectorize(mols)), dtype=np.float32)
        if latents is None:
            latents = np.zeros((n,) + lat.shape[1:], dtype=np.float32)
        latents[start:start + len(block)] = lat
        valid[start:start + len(block)] = ok
        done += len(block)
        if start % (CHUNK * 5) == 0:
            print(f"{label}: {done}/{n} encoded, invalid so far {int((~valid[:done]).sum())}", flush=True)
    np.save(OUT / f"{label}_latents.npy", latents)
    np.save(OUT / f"{label}_valid.npy", valid)
    with (OUT / f"{label}_rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["row", "smiles", "pdb_path"])
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"row": i, "smiles": r.get("smiles", ""), "pdb_path": r.get("pdb_path", "")})
    norms = np.linalg.norm(latents.reshape(n, -1), axis=1)
    return dict(n=n, rows=n, valid=int(valid.sum()), norm_mean=float(norms.mean()),
                norm_median=float(np.median(norms)), shape=list(latents.shape))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("loading official DDC ...", flush=True)
    model = ddc.DDC(model_name=MODEL)
    print("model loaded; code dim", model.codelayer_dim, flush=True)

    manifest = {
        "model_zip": MODEL + ".zip",
        "model_sha256": sha256(MODEL + ".zip"),
        "train_csv_sha256": sha256(f"{REPO}/data/final_filtered_train.csv"),
        "test_csv_sha256": sha256(f"{REPO}/data/final_filtered_test.csv"),
        "chunk": CHUNK, "space": "official_chembl_DDC", "splits": {},
    }
    for label, path in (("train", f"{REPO}/data/final_filtered_train.csv"),
                        ("test", f"{REPO}/data/final_filtered_test.csv")):
        manifest["splits"][label] = encode_csv(model, path, label)
        print(label, manifest["splits"][label], flush=True)

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", OUT / "manifest.json")


if __name__ == "__main__":
    main()

"""Build the training table for the condition adapter.

Joins, for every official row (53,268 train / 47 test):
  * ligand latent  <- official DDC encoding (R0, work/official_space/*_latents.npy)
  * pocket feature <- the 768-d HGNN-MCF cache (protein_hgnn_mcf_{train,test}.npy), matched by
                      pocket PDB basename (exact (path, smiles) matching only covers 34%, because
                      the staging copy re-canonicalised SMILES).
Pocket features are ligand-independent, so several official rows may share one staging row.

Outputs work/adapter_data/{train,test}.npz + manifest.json + coverage report.
"""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

REPO = Path("/root/autodl-tmp/work/official/PAMol")
META = Path("/root/autodl-tmp/pamol_run_now/experiments/pamol_v7_fast/metadata")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
SPACE = Path("/root/autodl-tmp/work/official_space")
OUT = Path("/root/autodl-tmp/work/adapter_data")
OUT.mkdir(parents=True, exist_ok=True)


def base(p):
    return os.path.basename(p).strip()


def build(staging_csv, split):
    by_base = {}
    with open(staging_csv, newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            by_base.setdefault(base(r["pdb_path"]), []).append(i)
    feats = np.load(FEAT / f"protein_hgnn_mcf_{split}.npy", mmap_mode="r")
    return by_base, feats


def main():
    lanes = {}
    for split, staging, official, lat_file, valid_file, rows_file in (
        ("train", META / "staging_train_grouped.csv", REPO / "data/final_filtered_train.csv",
         "train_latents.npy", "train_valid.npy", "train_rows.csv"),
        ("test", META / "staging_test_grouped.csv", REPO / "data/final_filtered_test.csv",
         "test_latents.npy", "test_valid.npy", "test_rows.csv"),
    ):
        by_base, feats = build(staging, split)
        off_rows = list(csv.DictReader(open(official)))
        latents = np.load(SPACE / lat_file)
        valid = np.load(SPACE / valid_file)
        n = len(off_rows)
        pocket_feat = np.zeros((n, feats.shape[1]), dtype=np.float32)
        feat_row = np.full(n, -1, dtype=np.int64)
        matched = np.zeros(n, dtype=bool)
        for i, r in enumerate(off_rows):
            cands = by_base.get(base(r["pdb_path"]))
            if not cands:
                continue
            j = cands[0]
            pocket_feat[i] = feats[j]
            feat_row[i] = j
            matched[i] = True
        lig = latents.reshape(n, -1).astype(np.float32)
        np.savez_compressed(
            OUT / f"{split}.npz",
            pocket= pocket_feat, ligand=lig, valid=valid, matched=matched, feat_row=feat_row,
        )
        pn = np.linalg.norm(pocket_feat[matched], axis=1) if matched.any() else np.array([0.0])
        ln = np.linalg.norm(lig[matched], axis=1) if matched.any() else np.array([0.0])
        lanes[split] = dict(
            rows=int(n), matched=int(matched.sum()), missing=int((~matched).sum()),
            unique_feat_rows=int(len(np.unique(feat_row[matched]))) if matched.any() else 0,
            pocket_norm_mean=round(float(pn.mean()), 3), ligand_norm_mean=round(float(ln.mean()), 3),
            ddc_valid=int(valid.sum()),
        )
        print(split, lanes[split], flush=True)

    manifest = {
        "official_csv": {"train": str(REPO / "data/final_filtered_train.csv"),
                         "test": str(REPO / "data/final_filtered_test.csv")},
        "ligand_space": "official_chembl_DDC (work/official_space/manifest.json)",
        "pocket_feature": "protein_hgnn_mcf_{split}.npy (self-trained HGNN-MCF, 768-d, NOT the paper's weights)",
        "join": "pocket PDB basename; SMILES not required because pocket features are ligand-independent",
        "splits": lanes,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", OUT / "manifest.json")


if __name__ == "__main__":
    main()

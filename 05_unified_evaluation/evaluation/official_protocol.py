#!/usr/bin/env python3
"""Official PAMol candidate protocol (`condition_sample` + `decode_crossdock`).

Official code (runners/TrainModelRunner.py, decode.py):
    valid_smiles = []
    while len(valid_smiles) < 100:
        proteins_batch = feature_tensor.repeat(25600, 1)
        gen_mols = sampler.sample(proteins_batch.shape[0], proteins_batch)
        res = decode_crossdock(gen_mols, model=decoder)   # RDKit-valid & 20<len<120
        valid_smiles.extend(res)
    json.dump(valid_smiles, open('.../proteins/<pdb_key>.latent', 'w'))

`decode_crossdock` keeps every RDKit-readable SMILES with 20 < len(SMILES) < 120,
in decoding order, duplicates included.  `evaluate.py` then applies MolCleaner
and its own `20 <= len <= 120` check (see `official_evaluate.py`).

CLI (adapter for outputs already produced by `pmlab.sample` + `pmlab.decode_pool`):
    python -m evaluation.official_protocol from-decoded \
        --decoded <run>/decode/decoded.csv --attempts <run>/attempts.csv \
        --out <generated_dir>          # becomes <generated_dir>/proteins/<pdb_key>.latent
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RDLogger.DisableLog("rdApp.*")


def decode_crossdock_filter(smiles_iterable):
    """Official decode.py::decode_crossdock filter, order and duplicates kept."""
    valid_smiles = []
    for smi in smiles_iterable:
        if not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol and 20 < len(smi) < 120:
            valid_smiles.append(smi)
    return valid_smiles


def condition_sample_loop(sample_batch_fn, decode_batch_fn, min_valid=100, batch_size=25600):
    """Official `condition_sample` while-loop for one pocket.

    Parameters
    ----------
    sample_batch_fn : callable(int) -> latents for exactly `batch_size` samples
    decode_batch_fn : callable(latents) -> iterable of decoded SMILES (temp=0)
    Returns dict with all valid_smiles (entire last batch kept, no dedup) and history.
    """
    valid_smiles = []
    history = []
    while len(valid_smiles) < min_valid:
        latents = sample_batch_fn(batch_size)
        decoded = list(decode_batch_fn(latents))
        accepted = decode_crossdock_filter(decoded)
        valid_smiles.extend(accepted)
        history.append({"batch_size": int(batch_size), "decoded": len(decoded), "accepted": len(accepted)})
    return {"valid_smiles": valid_smiles, "batches": len(history), "history": history}


def write_latent_files(decoded_csv, attempts_csv, out_dir):
    """Write official `proteins/<pdb_key>.latent` JSON lists from pmlab outputs.

    decoded.csv : idx, smiles, valid   (pmlab.decode_pool; idx = attempt order)
    attempts.csv: row_index, attempt, group, key, pdb_path, ref_smiles
    """
    att = pd.read_csv(attempts_csv)
    dec = pd.read_csv(decoded_csv)
    if "idx" in dec.columns:
        dec = dec.sort_values("idx")
    if len(att) != len(dec):
        raise ValueError(f"attempts {len(att)} != decoded {len(dec)}")
    smi = dec["smiles"].fillna("").astype(str).to_numpy()
    row_ids = att["row_index"].to_numpy()
    proteins = Path(out_dir) / "proteins"
    proteins.mkdir(parents=True, exist_ok=True)
    manifest = {"rows": [], "rule": "official decode_crossdock: RDKit-valid and 20 < len(SMILES) < 120"}
    for row in sorted(pd.unique(row_ids)):
        mask = row_ids == row
        sub = att.loc[mask].sort_values("attempt")
        idx = sub.index.to_numpy()  # idx assigned by position if no idx column
        decoded_smiles = [str(x) for x in smi[idx]]
        valid = decode_crossdock_filter(decoded_smiles)
        pdb_path = str(sub["pdb_path"].iloc[0])
        gen_name = pdb_path.rstrip(".pdb") + ".latent"
        dest = proteins / gen_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w") as f:
            json.dump(valid, f)
        manifest["rows"].append({
            "row": int(row), "pdb_path": pdb_path, "key": str(sub["key"].iloc[0]),
            "n_attempts": int(mask.sum()), "n_decoded": len(decoded_smiles),
            "n_valid_smiles": len(valid), "latent": str(dest),
        })
    with open(proteins / "conversion_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("from-decoded", help="convert pmlab decoded.csv/attempts.csv to official .latent JSON")
    p.add_argument("--decoded", required=True)
    p.add_argument("--attempts", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "from-decoded":
        m = write_latent_files(args.decoded, args.attempts, args.out)
        print(json.dumps({"rows": len(m["rows"]), "total_valid": sum(r["n_valid_smiles"] for r in m["rows"]),
                          "out": str(Path(args.out) / "proteins")}, indent=2))


if __name__ == "__main__":
    main()

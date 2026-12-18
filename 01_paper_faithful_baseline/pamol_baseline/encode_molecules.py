from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem


def main():
    ap = argparse.ArgumentParser(description="Encode official CrossDocked SMILES with the pretrained ChEMBL DDC.")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--ddc-root", type=Path, required=True,
                    help="Path to 00_original_official_code/source (contains autoencoder/ and ddc_pub/).")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smiles-column", default="smiles")
    ap.add_argument("--model-version", choices=["chembl", "moses"], default="chembl")
    args = ap.parse_args()
    sys.path.insert(0, str(args.ddc_root.resolve()))
    from ddc_pub import ddc_v3 as ddc
    df = pd.read_csv(args.csv)
    if args.smiles_column not in df.columns:
        raise KeyError(f"Missing SMILES column {args.smiles_column!r} in {args.csv}")
    smiles = df[args.smiles_column].astype(str).tolist()
    mols = []
    bad = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            bad.append(i)
        else:
            mols.append(Chem.rdchem.Mol.ToBinary(mol))
    if bad:
        raise ValueError(f"{len(bad)} invalid SMILES rows; refusing to silently break pocket/ligand row alignment. First indices: {bad[:20]}")
    model_path = args.ddc_root / "ddc_pub" / f"{args.model_version}_pretrained"
    model = ddc.DDC(model_name=str(model_path))
    latent = np.asarray(model.transform(model.vectorize(mols)), dtype=np.float32)
    latent = latent.reshape(len(smiles), -1)
    if latent.shape[1] != 512:
        raise ValueError(f"Expected 512-d DDC representation, got {latent.shape}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, latent)
    meta = {"source_csv": str(args.csv.resolve()), "rows": len(smiles), "shape": list(latent.shape),
            "ddc_model": args.model_version, "representation": "raw ChEMBL DDC latent; no normalization",
            "invalid_smiles": 0}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__": main()

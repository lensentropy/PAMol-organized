from __future__ import annotations

"""Public GitHub implementation's ChEMBL DDC latent representation."""

import sys
from pathlib import Path
import numpy as np
from rdkit import Chem


def encode_smiles_with_ddc(smiles, ddc_root: str | Path, model_version: str = "chembl"):
    ddc_root = Path(ddc_root)
    if str(ddc_root.resolve()) not in sys.path:
        sys.path.insert(0, str(ddc_root.resolve()))
    from ddc_pub import ddc_v3 as ddc
    mols, invalid = [], []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            invalid.append(int(i))
        else:
            mols.append(Chem.rdchem.Mol.ToBinary(mol))
    if invalid:
        raise ValueError(f"{len(invalid)} invalid SMILES rows; first indices: {invalid[:20]}")
    model_path = ddc_root / "ddc_pub" / f"{model_version}_pretrained"
    model = ddc.DDC(model_name=str(model_path))
    latent = np.asarray(model.transform(model.vectorize(mols)), dtype=np.float32).reshape(len(smiles), -1)
    if latent.shape != (len(smiles), 512):
        raise ValueError(f"Expected DDC [N,512], got {latent.shape}")
    return latent

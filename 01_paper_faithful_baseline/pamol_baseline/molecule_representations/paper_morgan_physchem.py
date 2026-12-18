from __future__ import annotations

"""Paper-described molecular representation: Morgan fingerprint + 5 RDKit descriptors.

The paper does not report Morgan radius/bit length or the exact MLP architecture
used to obtain the stated 512-d F_m. Defaults here are explicit implementation
choices (radius=2, 2048 bits, two-layer MLP input->1024->512 with ReLU); they are
recorded in metadata and are not claimed to be uniquely specified by the paper.
"""

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

PAPER_FEATURE_ORDER = ("MorganFingerprint", "LogP", "TPSA", "MW", "HBA", "HBD")


@dataclass(frozen=True)
class PaperMoleculeFeatureConfig:
    radius: int = 2
    n_bits: int = 2048
    include_chirality: bool = False
    descriptor_order: tuple[str, ...] = ("LogP", "TPSA", "MW", "HBA", "HBD")
    output_dim: int = 512
    projection: str = "two_layer_mlp_hidden_1024_relu"

    def to_dict(self):
        value = asdict(self)
        value["descriptor_order"] = list(self.descriptor_order)
        return value


def encode_paper_molecule(mol_or_smiles, config: PaperMoleculeFeatureConfig | None = None) -> np.ndarray:
    """Return raw concatenated Morgan bits and five physicochemical values.

    Output dimension is ``n_bits + 5``. The 512-d F_m projection is a trainable
    two-layer MLP in ``models.PaperMoleculeProjector``. It is pretrained with
    the supplementary SMILES decoder, then frozen during adversarial training.
    """
    config = config or PaperMoleculeFeatureConfig()
    mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None:
        raise ValueError(f"Invalid SMILES: {mol_or_smiles!r}")
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
        mol, radius=config.radius, nBits=config.n_bits,
        useChirality=config.include_chirality,
    )
    bits = np.zeros((config.n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, bits)
    props = np.asarray([
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Descriptors.MolWt(mol),
        float(rdMolDescriptors.CalcNumHBA(mol)),
        float(rdMolDescriptors.CalcNumHBD(mol)),
    ], dtype=np.float32)
    result = np.concatenate([bits, props]).astype(np.float32)
    if result.shape != (config.n_bits + 5,) or not np.isfinite(result).all():
        raise ValueError("Paper molecule feature vector has invalid shape or non-finite values")
    return result


def encode_smiles(smiles: Iterable[str], config: PaperMoleculeFeatureConfig | None = None):
    config = config or PaperMoleculeFeatureConfig()
    rows, invalid = [], []
    for i, smi in enumerate(smiles):
        try:
            rows.append(encode_paper_molecule(str(smi), config))
        except Exception as exc:
            invalid.append({"row": int(i), "smiles": str(smi), "error": repr(exc)})
    if invalid:
        raise ValueError(f"{len(invalid)} invalid molecules; first errors: {invalid[:5]}")
    return np.stack(rows, axis=0) if rows else np.empty((0, config.n_bits + 5), np.float32)

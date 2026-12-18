"""Drop-in for the MolCleaner that official `evaluate.py` imports.

Official code:
    from utils.crossdock.clean import *
    ...
    cleaner = MolCleaner()
    smi = cleaner.process(smiles)
The public PAMol repository (YICHUANSYQ/PAMol) does not ship
`utils/crossdock/clean.py`.  This implementation follows the standard
CrossDocked cleaning convention used by the released docking code
(largest fragment + RDKit functional-group normalisation + isomeric SMILES);
the official `evaluate.py` length/RDKit checks are then applied unchanged.
"""

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


class MolCleaner:
    """Normalise standard group encodings and keep the largest component."""

    def __init__(self):
        self.normalizer = rdMolStandardize.Normalizer()

    def process(self, smiles):
        if not isinstance(smiles, str) or not smiles.strip():
            return None
        text = smiles.strip()
        mol = Chem.MolFromSmiles(text)
        if mol is None or not mol.GetNumAtoms():
            return None
        original = Chem.MolToSmiles(mol, isomericSmiles=True)
        normalized = self.normalizer.normalize(mol)
        fragments = Chem.GetMolFrags(normalized, asMols=True, sanitizeFrags=True)
        if not fragments:
            return None
        # A tie retains original component order, as in the released docking prep.
        parent = max(fragments, key=lambda x: x.GetNumAtoms())
        product = Chem.MolToSmiles(parent, isomericSmiles=True)
        # Keep the original text if cleanup leaves the molecule unchanged.
        return text if product == original else product

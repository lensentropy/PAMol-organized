"""Embed one SMILES and convert to pdbqt. Run as a subprocess so a hang can be killed.

    python embed_one.py "<smiles>" /path/ligands/<hash>.pdbqt

Exits 0 and writes the pdbqt on success, exits 1 on any failure.
"""
import os
import subprocess
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def main():
    smi, dest = sys.argv[1], sys.argv[2]
    if os.path.exists(dest):
        return 0
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None or m.GetNumHeavyAtoms() > 60:
        return 1
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
        return 1
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=150)
    except Exception:
        pass
    tmp = dest + ".sdf"
    Chem.MolToMolFile(m, tmp)
    r = subprocess.run(["obabel", "-i", "sdf", tmp, "-o", "pdbqt", "-O", dest],
                       capture_output=True, text=True, timeout=60)
    if os.path.exists(tmp):
        os.remove(tmp)
    return 0 if os.path.exists(dest) else 1


if __name__ == "__main__":
    raise SystemExit(main())

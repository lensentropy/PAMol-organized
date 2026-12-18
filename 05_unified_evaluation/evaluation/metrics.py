"""PAMol metric definitions with public-release and corrected variants.

Sources (YICHUANSYQ/PAMol):
  * evaluate.py -> SA / QED / LogP / Lipinski
  * score_func.py -> obey_lipinski_official() (verbatim, including the
    walrus-precedence bug); obey_lipinski_corrected() applies -2 <= LogP <= 5
  * sascorer.py -> compute_sa_score(): returns (raw SA, SA_norm), where
    SA_norm = round((10 - raw) / 9, 2)
  * similarity.py -> mean pairwise 1 - Tanimoto(radius=2, nBits=1024) per pocket
"""

from __future__ import annotations

import gzip
import importlib.util
import os
import pickle
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski
from rdkit.Chem.Descriptors import MolLogP, qed  # official evaluate.py imports

RDLogger.DisableLog("rdApp.*")


def obey_lipinski_official(mol):
    """Reproduce the public release's actual Lipinski implementation.

    The original walrus expression assigns a boolean to `logp`, so its upper
    bound is vacuous. This is retained only for source-compatible reporting.
    """
    mol = deepcopy(mol)
    Chem.SanitizeMol(mol)
    rule_1 = Descriptors.ExactMolWt(mol) < 500
    rule_2 = Lipinski.NumHDonors(mol) <= 5
    rule_3 = Lipinski.NumHAcceptors(mol) <= 10
    rule_4 = (logp := Crippen.MolLogP(mol) >= -2) & (logp <= 5)
    rule_5 = Chem.rdMolDescriptors.CalcNumRotatableBonds(mol) <= 10
    return int(np.sum([int(a) for a in [rule_1, rule_2, rule_3, rule_4, rule_5]]))


def obey_lipinski_corrected(mol):
    """Correct five-rule count with the intended -2 <= LogP <= 5 interval."""
    mol = deepcopy(mol)
    Chem.SanitizeMol(mol)
    rule_1 = Descriptors.ExactMolWt(mol) < 500
    rule_2 = Lipinski.NumHDonors(mol) <= 5
    rule_3 = Lipinski.NumHAcceptors(mol) <= 10
    logp = Crippen.MolLogP(mol)
    rule_4 = -2 <= logp <= 5
    rule_5 = Chem.rdMolDescriptors.CalcNumRotatableBonds(mol) <= 10
    return int(np.sum([int(a) for a in [rule_1, rule_2, rule_3, rule_4, rule_5]]))


# Backwards-compatible name: `obey_lipinski` means the corrected scientific rule.
def obey_lipinski(mol):
    return obey_lipinski_corrected(mol)


def tanimoto_sim(mol, ref):
    """Official evaluation/similarity.py, copied verbatim."""
    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(ref, 2, nBits=1024)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def calculate_diversity(pocket_mols):
    """Official evaluation/similarity.py, copied verbatim."""
    if len(pocket_mols) < 2:
        return 0.0
    div = 0
    total = 0
    for i in range(len(pocket_mols)):
        for j in range(i + 1, len(pocket_mols)):
            div += 1 - tanimoto_sim(pocket_mols[i], pocket_mols[j])
            total += 1
    return div / total


# --------------------------------------------------------------------------
# Official sascorer (evaluation/sascorer.py) wrapper
# --------------------------------------------------------------------------

_FPSCORES_LOADED_FROM = None


def _find_fpscores(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("PAMOL_FPSCORES")
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().with_name("fpscores.pkl.gz"))
    try:
        import rdkit
        candidates.append(Path(rdkit.__file__).resolve().parent / "Contrib" / "SA_Score" / "fpscores.pkl.gz")
    except Exception:
        pass
    # also accept an installed rdkit.Contrib.SA_Score package location
    try:
        from rdkit.Contrib.SA_Score import sascorer as _std_sa
        candidates.append(Path(_std_sa.__file__).resolve().with_name("fpscores.pkl.gz"))
    except Exception:
        pass
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "fpscores.pkl.gz not found for the official sascorer; pass --fpscores or set PAMOL_FPSCORES"
    )


def _load_official_sascorer(fpscores=None):
    global _FPSCORES_LOADED_FROM
    if _FPSCORES_LOADED_FROM is not None and fpscores is None:
        return sys.modules["evaluation.sascorer"]
    try:
        from evaluation import sascorer as official_sascorer
    except Exception:  # loaded by path when this file is used outside the package
        here = Path(__file__).resolve().parent / "sascorer.py"
        spec = importlib.util.spec_from_file_location("pamol_official_sascorer", here)
        official_sascorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official_sascorer)
    path = _find_fpscores(fpscores)
    # official readFragmentScores appends '.pkl.gz' to the given stem
    stem = str(path)[:-7]
    official_sascorer.readFragmentScores(stem)
    _FPSCORES_LOADED_FROM = str(path)
    sys.modules["evaluation.sascorer"] = official_sascorer
    return official_sascorer


def compute_sa_score(rdmol, fpscores=None):
    """Official evaluation/sascorer.py compute_sa_score(rdmol).

    Returns (raw_sa, sa_norm) where sa_norm = round((10 - raw_sa) / 9, 2).
    The official evaluate.py assigns `_, g_sa = compute_sa_score(mol)` so the
    reported SA metric is this normalised, 2-decimal rounded value.
    """
    module = _load_official_sascorer(fpscores)
    return module.compute_sa_score(rdmol)


def qed_score(mol):
    """Official evaluate.py: qed(mol) from rdkit.Chem.Descriptors."""
    return qed(mol)


def logp_score(mol):
    """Official evaluate.py: MolLogP(mol) from rdkit.Chem.Descriptors."""
    return MolLogP(mol)

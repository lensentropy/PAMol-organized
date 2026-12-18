import numpy as np
import pytest

pytest.importorskip("rdkit")
from pamol_baseline.molecule_representations.paper_morgan_physchem import (
    PaperMoleculeFeatureConfig, encode_paper_molecule,
)


def test_paper_molecule_representation_is_morgan_plus_five_rdkit_properties():
    cfg=PaperMoleculeFeatureConfig(radius=2,n_bits=2048)
    x=encode_paper_molecule("CCO",cfg)
    assert x.shape==(2053,)
    assert np.isfinite(x).all()
    assert set(np.unique(x[:2048])).issubset({0.0,1.0})
    # The final five values are LogP, TPSA, MW, HBA, HBD in that order.
    assert x[-5] != 0.0
    assert x[-3] > 0.0
    assert x[-2] >= 0.0 and x[-1] >= 0.0

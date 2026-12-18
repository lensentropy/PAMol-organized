import numpy as np
import pytest

pytest.importorskip("Bio")
from pamol_baseline.preprocess_pdb import residue_feature_vector


def test_original_pamol_residue_feature_layout_is_34_dimensions():
    feat = residue_feature_vector("ALA", "H", 0.25, -1.1, 2.2)
    assert feat.shape == (34,)
    assert np.isclose(feat[:8].sum(), 1.0)
    assert np.allclose(feat[8:11], [0.25, -1.1, 2.2])
    assert np.isclose(feat[11:31].sum(), 1.0)
    assert np.allclose(feat[31:34], [0, 0, 0])

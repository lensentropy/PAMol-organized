import numpy as np
from pamol_baseline.data import common_subset_indices, pocket_fingerprint


def test_common_subset_indices_filters_train_and_dev_by_real_coordinates():
    rows = {
        "is_dev": np.asarray([False, False, True, True, False, True]),
        "coord_ok": np.asarray([True, False, True, False, True, True]),
        "group": np.asarray(["a", "a", "b", "b", "c", "d"], dtype=object),
        "pdb_path": np.asarray(["a/1.pdb", "a/2.pdb", "b/1.pdb", "b/2.pdb", "c/1.pdb", "d/1.pdb"], dtype=object),
        "key": np.asarray(["a", "a", "b", "b", "c", "d"], dtype=object),
    }
    class Rows(dict):
        @property
        def files(self): return list(self.keys())
    rows = Rows(rows)
    train_idx, dev_idx = common_subset_indices(rows)
    assert train_idx.tolist() == [0, 4]
    assert dev_idx.tolist() == [2, 5]
    assert all(rows["coord_ok"][train_idx]) and all(rows["coord_ok"][dev_idx])
    assert pocket_fingerprint(rows, dev_idx) == pocket_fingerprint(rows, dev_idx[::-1])

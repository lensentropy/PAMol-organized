"""Pure-numpy check of the v2 split builder (no torch/rdkit)."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from bwm.make_v2_split import build_split  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "official_space").mkdir()
        (root / "dev_split").mkdir()
        keys = ["A"] * 2 + ["B"] * 2 + ["C"] + ["D"] * 2
        rows = pd.DataFrame({
            "row": np.arange(7),
            "pdb_path": [f"{k}/x_{i}.pdb" for i, k in enumerate(keys)],
            "smiles": ["C"] * 7,
        })
        rows.to_csv(root / "official_space" / "train_rows.csv", index=False)
        split = {
            "dev_pockets": ["B"],
            "official_test_pockets": ["C"],
            "n_dev_pairs": 2,
            "n_dev_pockets": 1,
            "n_train_pairs": 4,
        }
        (root / "dev_split" / "dev_split.json").write_text(json.dumps(split), encoding="utf-8")
        np.save(root / "dev_split" / "train_pairs.npy", np.array([0, 1, 5, 6], dtype=np.int64))
        np.save(root / "dev_split" / "dev_pairs.npy", np.array([2, 3], dtype=np.int64))
        locked = {"keys": ["A"], "total_ligands": 2, "seed": 7, "sha256": "abc"}
        locked_path = root / "locked.json"
        locked_path.write_text(json.dumps(locked), encoding="utf-8")

        out = root / "dev_split_v2"
        summary = build_split(root, locked_path, out)
        train = np.load(out / "train_pairs.npy")
        dev = np.load(out / "dev_pairs.npy")
        locked_rows = np.load(out / "locked_pairs.npy")
        v2 = json.loads((out / "dev_split.json").read_text(encoding="utf-8"))

        assert train.tolist() == [5, 6], train
        assert dev.tolist() == [2, 3], dev
        assert locked_rows.tolist() == [0, 1], locked_rows
        assert "train_pairs" not in v2 and "dev_pairs" not in v2
        assert v2["dev_pockets"] == ["B"] and v2["official_test_pockets"] == ["C"]
        assert v2["v2_locked_pockets"] == ["A"]
        assert v2["n_train_pairs"] == 2 and v2["n_locked_pairs"] == 2
        assert summary["n_locked_pairs"] == 2

        again = build_split(root, locked_path, out)
        assert again["n_train_pairs"] == 2
        print("test_v2_split OK")


if __name__ == "__main__":
    main()

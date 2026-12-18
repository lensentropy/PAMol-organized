"""Build the clean v2 split: drop the locked proteins from Phase 1 training pairs.

The locked set (BWM_PAMol/data/v2_locked40.json) was selected from pockets that v1
never used for dev, world-model training, or the official test.  This script only
removes their rows from the training pairs; the dev pairs and the official test
pockets are untouched.  It is deliberately independent of rdkit so it can run
without the molecule stack.
"""
import argparse
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd


def pocket_key(value):
    """First directory component of an official CrossDocked pocket path."""
    p = PurePosixPath(str(value).strip().replace("\\", "/"))
    if p.is_absolute() or len(p.parts) < 2 or p.parts[0] == "..":
        raise ValueError(f"Expected a relative CrossDocked pocket path: {value!r}")
    return p.parts[0]


def _read_locked(path):
    locked = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(locked, dict) or not locked.get("keys"):
        raise ValueError(f"{path}: expected a mapping with a non-empty keys list")
    keys = [str(k) for k in locked["keys"]]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate locked keys")
    return locked, keys


def build_split(data_root, locked_path, out_dir=None, force=False):
    """Create <data_root>/dev_split_v2 and return a summary dict."""
    root = Path(data_root)
    locked, locked_keys = _read_locked(locked_path)
    rows = pd.read_csv(root / "official_space" / "train_rows.csv", keep_default_na=False)
    if "row" not in rows.columns or "pdb_path" not in rows.columns:
        raise ValueError("train_rows.csv must contain row and pdb_path columns")
    if not np.array_equal(rows["row"].to_numpy(), np.arange(len(rows))):
        raise ValueError("train_rows.csv row column must be 0..N-1 in order")

    key = rows["pdb_path"].map(pocket_key).to_numpy()
    train_keys = set(key.tolist())
    missing = set(locked_keys) - train_keys
    if missing:
        raise ValueError(f"locked keys missing from train_rows.csv: {sorted(missing)[:5]}")

    split_path = root / "dev_split" / "dev_split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_pairs = np.load(root / "dev_split" / "train_pairs.npy", allow_pickle=False)
    dev_pairs = np.load(root / "dev_split" / "dev_pairs.npy", allow_pickle=False)
    for name, ids in (("train_pairs", train_pairs), ("dev_pairs", dev_pairs)):
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"{name} must be a 1-D integer array")
        if len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= len(rows):
            raise ValueError(f"{name} has invalid indices")

    dev_pockets = set(map(str, split.get("dev_pockets", [])))
    test_pockets = set(map(str, split.get("official_test_pockets", [])))
    if set(locked_keys) & dev_pockets:
        raise ValueError("locked keys overlap dev_pockets")
    if set(locked_keys) & test_pockets:
        raise ValueError("locked keys overlap official_test_pockets")

    locked_mask = np.isin(key, np.asarray(locked_keys, dtype=object))
    locked_pairs = np.flatnonzero(locked_mask).astype(np.int64)
    expected = locked.get("total_ligands")
    if expected is not None and int(expected) != len(locked_pairs):
        raise ValueError(f"locked ligand count mismatch: JSON {expected}, rows {len(locked_pairs)}")

    train_v2 = np.setdiff1d(train_pairs, locked_pairs, assume_unique=True).astype(np.int64)
    if np.intersect1d(train_v2, locked_pairs).size:
        raise ValueError("locked rows remain in train_pairs_v2")
    if np.intersect1d(dev_pairs, locked_pairs).size:
        raise ValueError("locked rows appear in dev_pairs")

    out = Path(out_dir) if out_dir else root / "dev_split_v2"
    summary = {
        "data_root": str(root),
        "out": str(out),
        "n_rows": int(len(rows)),
        "n_train_pairs": int(len(train_v2)),
        "n_dev_pairs": int(len(dev_pairs)),
        "n_locked_pairs": int(len(locked_pairs)),
        "n_locked_keys": int(len(locked_keys)),
        "n_dev_pockets": int(len(dev_pockets)),
        "n_test_pockets": int(len(test_pockets)),
    }
    if out.exists() and not force:
        same = (
            (out / "train_pairs.npy").is_file()
            and (out / "dev_pairs.npy").is_file()
            and (out / "locked_pairs.npy").is_file()
            and np.array_equal(np.load(out / "train_pairs.npy"), train_v2)
            and np.array_equal(np.load(out / "dev_pairs.npy"), dev_pairs)
            and np.array_equal(np.load(out / "locked_pairs.npy"), locked_pairs)
        )
        if same:
            print(f"{out} already matches; nothing to do (use --force to rewrite)")
            return summary
        raise FileExistsError(f"{out} exists with different content; use --force")

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_pairs.npy", train_v2)
    np.save(out / "dev_pairs.npy", dev_pairs)
    np.save(out / "locked_pairs.npy", locked_pairs)

    v2 = dict(split)
    v2.pop("train_pairs", None)
    v2.pop("dev_pairs", None)
    v2["n_train_pairs"] = int(len(train_v2))
    v2["n_dev_pairs"] = int(len(dev_pairs))
    v2["n_locked_pairs"] = int(len(locked_pairs))
    v2["v2_locked_pockets"] = sorted(locked_keys)
    v2["v2_seed"] = locked.get("seed")
    v2["v2_sha256"] = locked.get("sha256")
    (out / "dev_split.json").write_text(json.dumps(v2, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--locked", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    build_split(args.data_root, args.locked, args.out, args.force)


if __name__ == "__main__":
    main()

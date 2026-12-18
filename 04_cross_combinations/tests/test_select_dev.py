import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from select_dev import read_run


def _write_run(root, pdb_path="p1/pocket.pdb", group="p1", key="p1", fingerprint_override=None):
    (root / "metrics").mkdir(parents=True)
    rows = [{"pdb_path": pdb_path, "key": key, "group": group,
             "n_attempts": 1000, "high_affinity_rate": 0.25}]
    with (root / "metrics" / "per_pocket.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    payload = "\t".join((pdb_path.replace("\\", "/"), key, group))
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if fingerprint_override is not None:
        fingerprint = fingerprint_override
    (root / "meta.json").write_text(json.dumps({
        "split": "dev", "cond_mode": "correct", "attempts_per_row": 1000,
        "seed": 0, "coordinate_subset": "coord_ok_true",
        "pocket_fingerprint": fingerprint, "train_row_hash": "rows-hash",
    }))


def test_read_run_checks_pocket_fingerprint_and_shared_subset(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_run(run)
    score, fingerprint, meta = read_run(run, "dev", 1000, 0, "high_affinity_rate")
    assert score == 0.25
    assert fingerprint == [("p1/pocket.pdb", "p1", "p1")]
    assert meta["coordinate_subset"] == "coord_ok_true"


def test_read_run_rejects_mismatched_declared_pocket_fingerprint(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_run(run, fingerprint_override="not-the-pocket-hash")
    with pytest.raises(ValueError, match="pocket_fingerprint"):
        read_run(run, "dev", 1000, 0, "high_affinity_rate")

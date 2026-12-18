"""Pure-numpy check of the headroom statistics (no torch/rdkit)."""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from bwm.headroom import compare, summarize  # noqa: E402


def make_run(hold):
    n = 6
    joint = np.zeros((n, 6), dtype=bool)
    joint[:, 4] = hold
    # B pocket (starts 2,3) and C start 5 have one rescuing non-HOLD branch.
    joint[2, 0] = True
    joint[3, 5] = True
    joint[5, 2] = True
    valid = joint.copy()
    qed = np.where(joint, 0.8, np.nan).astype(np.float32)
    run = {
        "joint": joint, "valid": valid, "qed": qed,
        "disp": np.linspace(0.1, 1.2, n * 6, dtype=np.float32).reshape(n, 6),
        "norm0": np.ones(n, np.float32),
        "norm1": np.ones((n, 6), np.float32),
        "pocket_id": np.array([0, 0, 1, 1, 2, 2], np.int64),
        "pocket_key": np.array(["A", "B", "C"]),
        "threshold": np.float32(0.75),
        "_path": "synthetic", "_sha256": "x",
    }
    return run


def main():
    hold = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    run = make_run(hold)
    s = summarize(run, n_boot=200, seed=0)
    assert abs(s["hold_joint"] - 0.5) < 1e-9, s["hold_joint"]
    assert abs(s["oracle_joint"] - 1.0) < 1e-9, s["oracle_joint"]
    assert abs(s["gain"] - 0.5) < 1e-9, s["gain"]
    assert abs(s["hold_best"] - 0.5) < 1e-9, s["hold_best"]
    assert abs(s["p_fail"] - 0.5) < 1e-9, s["p_fail"]
    assert abs(s["rescue"] - 1.0) < 1e-9, s["rescue"]
    assert abs(s["per_branch"]["hold"]["joint_mean_start"] - 0.5) < 1e-9
    assert abs(s["per_branch"]["fix0"]["joint_mean_start"] - 1 / 6) < 1e-9
    assert abs(s["per_branch"]["random"]["joint_mean_start"] - 1 / 6) < 1e-9
    assert s["disp_bins"] and len(s["disp_bins"]) == 5

    again = summarize(run, n_boot=200, seed=0)
    assert again["gain_ci"] == s["gain_ci"]

    run2 = make_run(np.ones(6, dtype=bool))
    s2 = summarize(run2, n_boot=200, seed=0)
    cmp = compare(s2, s)
    # Pocket-level means: run1 HOLD = (1 + 0 + 0.5) / 3 = 0.5; run2 = 1.0.
    assert abs(cmp["hold"]["mean"] - 0.5) < 1e-9, cmp["hold"]
    assert abs(cmp["gain"]["mean"] - (-0.5)) < 1e-9, cmp["gain"]
    print("test_headroom OK")


if __name__ == "__main__":
    main()

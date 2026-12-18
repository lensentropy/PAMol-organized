"""Score a docked pool: mean Vina, HighAff = P(gen_vina < ref_vina), plus chemistry metrics.

    python score_pool.py --pool pools/flow_hgnn --index test47_index.json --out pools/flow_hgnn/score.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--index", default="/root/autodl-tmp/work/fm/test47_index.json")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    p = Path(args.pool)
    idx = json.loads(Path(args.index).read_text())
    dock = json.loads((p / "dock.json").read_text())
    per = dock.get("per_pocket", dock)
    chem = json.loads((p / "metrics.json").read_text()) if (p / "metrics.json").exists() else {}

    rows, vina, better, refs = [], [], [], []
    for row, rec in per.items():
        if row not in idx or rec.get("vina") is None:
            continue
        rows.append(row)
        vina.append(rec["vina"])
        refs.append(idx[row]["ref_vina"])
        if "better" in rec:
            better.append(rec["better"])
        else:
            better.append(float(rec["vina"] < idx[row]["ref_vina"]))

    out = {
        "pool": str(p),
        "pockets": len(rows),
        "vina_mean": round(float(np.mean(vina)), 3) if vina else None,
        "ref_mean": round(float(np.mean(refs)), 3) if refs else None,
        "delta": round(float(np.mean(np.array(vina) - np.array(refs))), 3) if refs else None,
        "high_aff": round(float(np.mean(better)), 4) if better else None,
        "chem": chem,
    }
    text = json.dumps(out, indent=1)
    (Path(args.out) if args.out else p / "score.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

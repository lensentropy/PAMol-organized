"""Build the docking index the existing dock_dev_validate.py expects, for the 47 test pockets.

Takes receptor/box from docking/reference_docking*.json and the pocket dirs, and pins the
reference Vina to whichever engine we actually dock with, so HighAff = P(gen < ref) is
computed against a consistent ruler.

    python make_test_index.py                 # -> test47_index.json  (vina 1.2.5 refs)
    python make_test_index.py --engine 112    # -> test47_index_112.json (1.1.2 refs)
"""
import argparse
import json
from pathlib import Path

W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["112", "125"], default="125")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ref_path = DOCK / ("reference_docking.json" if args.engine == "112" else "reference_docking_125.json")
    ref = json.loads(ref_path.read_text())
    out = {}
    missing = []
    for row, rec in ref.items():
        key = rec["key"]
        hits = sorted(DOCK.glob(f"*_{key}"))
        hits = [h for h in hits if (h / "receptor.pdbqt").exists()]
        if not hits:
            missing.append(key)
            continue
        c, s = rec["box_center"], rec["box_size"]
        out[str(int(row))] = {
            "key": key,
            "receptor_pdbqt": str(hits[0] / "receptor.pdbqt"),
            "box": [c[0], c[1], c[2], s[0], s[1], s[2]],
            "ref_vina": rec["ref_vina"],
        }
    path = Path(args.out) if args.out else (W / "fm" / f"test47_index{'' if args.engine == '125' else '_112'}.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} pockets from {ref_path.name} -> {path}")
    if missing:
        print("missing receptors:", missing)


if __name__ == "__main__":
    main()

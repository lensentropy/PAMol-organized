"""Part 1: complete the paper-protocol comparison to all 47 pairs (row-keyed, not pocket-keyed).

The 47 test pairs contain one duplicated pocket directory (NOS1_HUMAN_302_723_0) with two different
reference ligands; keying by directory silently drops one pair. This rebuilds the pair lists by ROW
index and docks the missing pair under the paper's qvina2.1 protocol.
"""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
QV = "/root/qvina_pkg/qvina2.1"


def build_pairs():
    rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))
    refs = []
    for i, r in enumerate(rows):
        refs.append({"row": i, "key": r["pdb_path"].split("/")[0],
                     "pdb": r["pdb_path"], "smiles": r["smiles"]})
    gen_rows = json.load(open(W / "docking/qvina_gen_pairs_rows.json")) if \
        (W / "docking/qvina_gen_pairs_rows.json").exists() else None
    return refs, rows, gen_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    refs, rows, _ = build_pairs()
    have = {}
    j = json.load(open(W / "docking/qvina_refs_paper.json"))
    # the existing run scored every row of qvinaref_pairs.json; map back by ordering
    old_pairs = json.load(open(W / "docking/qvinaref_pairs.json"))
    for p, r in zip(old_pairs, j["per_ligand"]):
        have[(p["key"], hashlib.md5(p["smiles"].encode()).hexdigest())] = r.get("vina")

    todo = []
    for r in refs:
        h = hashlib.md5(r["smiles"].encode()).hexdigest()
        if (r["key"], h) not in have:
            todo.append(r)
    print(f"pairs total {len(refs)} | already scored {len(refs) - len(todo)} | todo {len(todo)}")
    for t in todo:
        print("  missing:", t["row"], t["key"], t["pdb"])

    if not todo:
        print("nothing to do")
        return

    meta = []
    for t in todo:
        wd = W / "docking" / "qvina_missing" / f"row{t['row']:02d}"
        wd.mkdir(parents=True, exist_ok=True)
        rec = sorted((W / "docking").glob("*" + t["key"] + "/receptor.pdbqt"))[0]
        meta.append({"row": t["row"], "key": t["key"], "smiles": t["smiles"],
                     "receptor": str(rec), "wd": str(wd)})
    (W / "docking/qvina_missing_jobs.json").write_text(json.dumps(meta, indent=1))
    print(f"prepared {len(meta)} jobs -> docking/qvina_missing_jobs.json")


if __name__ == "__main__":
    main()

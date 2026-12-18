#!/usr/bin/env python3
"""Re-encode official TAPE sequences for repaired PAMol staging rows."""

import argparse
import csv
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from tape import ProteinBertModel, TAPETokenizer

from rebuild_egnn_coordinates import update_fused_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("physical", "original", "staging", "tape", "b0", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(args.physical / "graph_overrides", args.out / "graph_overrides")
    for name in ("coordinate_alignment.json", "train_coordinate_alignment.jsonl.gz", "test_coordinate_alignment.jsonl.gz"):
        shutil.copy2(args.physical / name, args.out / name)

    model = ProteinBertModel.from_pretrained(str(args.tape)).to(args.device).eval()
    tokenizer = TAPETokenizer(vocab="iupac")
    receipts = {}
    fit_stats = {}
    for lane, filename in (("train", "rows_v2.npz"), ("test", "test_rows_v2.npz")):
        with (args.staging / f"staging_{lane}.csv").open(newline="", encoding="utf-8-sig") as file:
            staging = list(csv.DictReader(file))
        with np.load(args.physical / filename, allow_pickle=True) as file:
            tables = dict(file)
        with np.load(args.original / filename, allow_pickle=True) as file:
            old_ids = file["graph_index"]
        with gzip.open(args.physical / f"{lane}_coordinate_alignment.jsonl.gz", "rt", encoding="utf-8") as file:
            rebuilt = {r["row"]: r for r in map(json.loads, file) if "graph_override_id" in r}
        corrections = []
        for row, (old_id, sequence) in enumerate(zip(old_ids, tables["seq"])):
            if staging[old_id]["sequence"] == sequence:
                continue
            source = rebuilt[row]
            if source["pdb_sequence"] != sequence:
                raise ValueError(f"{lane} row {row}: official sequence fails the physical PDB check")
            tokens = torch.tensor([tokenizer.encode(sequence)], device=args.device)
            with torch.no_grad():
                vectors = model(tokens)[0].mean(dim=1)[0].cpu().numpy()
            tables["ps"][row] = vectors
            corrections.append({"row": row, "pdb_path": source["pdb_path"],
                                "previous_pdb_path": staging[old_id]["pdb_path"],
                                "previous_graph_id": int(old_id), "new_graph_id": source["graph_override_id"]})
        targets = [(item["row"], args.out / "graph_overrides" / lane / f'{item["new_graph_id"]:06d}.npz')
                   for item in corrections]
        if targets:
            update_fused_targets(tables, targets, args.b0, args.device)
        if lane == "train":
            fit = tables["fp"][~tables["is_dev"].astype(bool)]
            fit_stats = {"fp_mean": fit.mean(axis=0).astype(np.float32),
                         "fp_std": np.maximum(fit.std(axis=0), 1.0e-3).astype(np.float32)}
        tables.update(fit_stats)
        np.savez(args.out / filename, **tables)
        receipts[lane] = corrections
        print(f"{lane}: {len(corrections)} TAPE vectors corrected", flush=True)
    (args.out / "sequence_correction.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

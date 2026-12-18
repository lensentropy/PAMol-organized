"""Verify our 47 test pockets against the official split_by_name.pt."""
import csv
import json
from pathlib import Path

import torch

W = Path("/root/autodl-tmp/work")
split = torch.load("/root/autodl-tmp/data/official/split_by_name.pt", map_location="cpu")
print("split keys:", list(split.keys()) if isinstance(split, dict) else type(split))
for k, v in split.items():
    print(f"  {k}: {len(v)} entries | sample {list(v)[:2]}")

rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))
our_keys = {r["pdb_path"].split("/")[0] for r in rows}


def keys_of(entries):
    out = set()
    for e in entries:
        path = e[0] if isinstance(e, (tuple, list)) else e
        out.add(str(path).split("/")[0])
    return out


test_keys = keys_of(split.get("test", []))
train_keys = keys_of(split.get("train", []))
print(f"\nour 47 test rows -> {len(our_keys)} unique pockets")
print(f"official test entries: {len(split.get('test', []))} -> {len(test_keys)} pockets")
inter = our_keys & test_keys
print(f"our pockets found in official test split: {len(inter)}/{len(our_keys)}")
missing = sorted(our_keys - test_keys)
if missing:
    print("  NOT in official test:", missing)
leak = our_keys & train_keys
print(f"our test pockets also present in official train: {len(leak)}")
print(f"official train: {len(split.get('train', []))} entries -> {len(train_keys)} pockets")
json.dump({"our_pockets": len(our_keys), "in_official_test": len(inter),
           "missing": missing, "leak_into_train": len(leak)},
          open(W / "official_split_check.json", "w"), indent=1)

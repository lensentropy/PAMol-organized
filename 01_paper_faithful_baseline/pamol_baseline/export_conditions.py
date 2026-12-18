from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import torch
from .data import PocketData
from .models import PocketConditioner


def load_conditioner(checkpoint, device):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ck.get("format") != "pamol-paper-method-baseline-v3":
        raise ValueError("Checkpoint is not a paper-method baseline checkpoint")
    model = PocketConditioner().to(device)
    model.load_state_dict(ck["conditioner"], strict=True)
    model.eval()
    return model, ck


def export_split(model, data, split, device, batch_size):
    rows = data.tr if split == "train" else data.te
    n = len(rows["pdb_path"])
    out = np.zeros((n, 512), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            ids = np.arange(start, min(n, start + batch_size))
            batch = data.graph_batch(ids, device=device, split=split)
            out[ids] = model(batch).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description="Export frozen E0 conditions for generator replacement experiments.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--graph-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    model, ck = load_conditioner(args.checkpoint, args.device)
    rep=ck.get("config",{}).get("molecule_representation")
    data = PocketData(args.data_root, args.graph_root, load_test=False, molecule_representation=rep)
    if ck.get("train_row_hash")!=data.train_row_hash:raise ValueError("Checkpoint and rows_v2 differ")
    if ck.get("config",{}).get("coordinate_subset") != "coord_ok_true":
        raise ValueError("B0/E0 checkpoint was not trained on the shared coord_ok=True subset")
    args.out.mkdir(parents=True, exist_ok=True)
    tr = export_split(model, data, "train", args.device, args.batch_size)
    np.save(args.out / "conditions_e0_train.npy", tr)
    meta = {"condition_name": "E0", "source_checkpoint": str(args.checkpoint.resolve()),
            "train_row_hash": data.train_row_hash,
            "train_shape": list(tr.shape), "test_shape": None,
            "dimension": 512, "frozen_for_generator_replacements": True,
            "coordinate_subset": data.coordinate_subset,"molecule_representation":data.molecule_representation,
            "eligible_train_rows": int(len(data.train_idx)),
            "dev_pocket_fingerprint": data.pocket_fingerprint(data.dev_idx),
            "test_exported": False,"baseline_best_epoch": ck.get("epoch")}
    (args.out / "conditions_e0.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__": main()

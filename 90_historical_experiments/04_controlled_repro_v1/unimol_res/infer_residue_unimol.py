"""Infer all-valid residue-level UniMol conditions for train/test rows."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from unimol_res.train_residue_unimol import (
    MAX_LEN,
    PAD,
    load_rows,
    make_model,
)


@torch.no_grad()
def predict_split(model, split, device, batch):
    n = len(split["tokens"])
    lens = split["lens"]
    indices = np.arange(n)
    shard = indices[dist.get_rank() :: dist.get_world_size()]
    order = shard[np.argsort(lens[shard], kind="stable")]
    out_idx, out_pred = [], []
    for start in range(0, len(order), batch):
        b = order[start : start + batch]
        L = int(lens[b].max())
        tok = torch.from_numpy(split["tokens"][b, :L]).to(device)
        coord = torch.from_numpy(split["coords"][b, :L]).to(device)
        et = tok.unsqueeze(-1) * 24 + tok.unsqueeze(-2)
        pm = torch.cdist(coord.float(), coord.float())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(tok, pm, coord, et)
        pred = F.normalize(pred.float(), dim=1) * (768 ** 0.5)
        out_idx.append(b)
        out_pred.append(pred.cpu().numpy())
    if out_idx:
        idx = np.concatenate(out_idx)
        pred = np.concatenate(out_pred)
    else:
        idx = np.zeros(0, dtype=np.int64)
        pred = np.zeros((0, 768), dtype=np.float32)
    return idx, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-test", type=int, default=0)
    args = ap.parse_args()
    if "RANK" not in os.environ:
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29532"
        os.environ["LOCAL_RANK"] = "0"
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    torch.manual_seed(0)
    np.random.seed(0)

    train, test = load_rows(args.data)
    if args.limit_train:
        train = {k: (v[: args.limit_train] if isinstance(v, np.ndarray) else v) for k, v in train.items()}
    if args.limit_test:
        test = {k: (v[: args.limit_test] if isinstance(v, np.ndarray) else v) for k, v in test.items()}
    model = make_model(None).cuda(local_rank)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, split in [("train", train), ("test", test)]:
        idx, pred = predict_split(model, split, local_rank, args.batch)
        np.savez(out / f"{name}_rank{rank}.npz", idx=idx, pred=pred)
        dist.barrier()
        if rank == 0:
            full = np.zeros((len(split["tokens"]), 768), dtype=np.float32)
            for r in range(world):
                s = np.load(out / f"{name}_rank{r}.npz")
                full[s["idx"]] = s["pred"]
            np.save(out / f"uni_{name}.npy", full)
            print(f"saved {name} {full.shape} {out / f'uni_{name}.npy'}", flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

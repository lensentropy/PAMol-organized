"""Train a residue-level UniMol unified encoder for the controlled PAMol panel.

Input per row: the pocket sequence (20 AA tokens) plus C-alpha coordinates.
One UniMol transformer encodes both; mean-pooled output is projected to the
768-d E0 F_p unit target (the same target used by E1-E8 in the controlled
reproject).  The MCF and the separate HGNN/TAPE encoders are not used.

Launch with torchrun, e.g.
  torchrun --nproc_per_node=4 train_residue_unimol.py --epochs 20 ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from unimol_res.unimol import UniMolModel


AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {a: i + 4 for i, a in enumerate(AA)}
PAD = 0
MAX_LEN = 128


class ResidueDictionary:
    def pad(self):
        return PAD

    def __len__(self):
        return 24


class ResidueUniMol(UniMolModel):
    """UniMol with a learned residue-position embedding."""

    def __init__(self, args, dictionary):
        super().__init__(args, dictionary)
        self.position_embedding = nn.Embedding(args.max_seq_len, args.encoder_embed_dim)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.proj = Projection(args.encoder_embed_dim, 768)
        # The pretrained embedding has a 10-token atom vocabulary; this is a
        # new 24-token residue vocabulary, so initialize it explicitly.
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embed_tokens.weight[self.padding_idx].zero_()

    def forward(self, src_tokens, src_distance, src_coord, src_edge_type):
        padding_mask = src_tokens.eq(self.padding_idx)
        if not padding_mask.any():
            padding_mask = None
        x = self.embed_tokens(src_tokens)
        pos = torch.arange(src_tokens.size(1), device=src_tokens.device)
        pe = self.position_embedding(pos).unsqueeze(0).expand_as(x)
        if padding_mask is not None:
            pe = pe.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        x = x + pe

        def get_dist_features(dist, et):
            n_node = dist.size(-1)
            gbf_feature = self.gbf(dist, et)
            gbf_result = self.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
            graph_attn_bias = graph_attn_bias.view(-1, n_node, n_node)
            return graph_attn_bias

        graph_attn_bias = get_dist_features(src_distance, src_edge_type)
        encoder_rep, _, _, _, _ = self.encoder(
            x, padding_mask=padding_mask, attn_mask=graph_attn_bias
        )
        mask = (src_tokens != self.padding_idx).unsqueeze(-1).type_as(encoder_rep)
        pooled = (encoder_rep * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.proj(pooled)


class Projection(nn.Module):
    def __init__(self, in_dim=512, out_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
        )

    def forward(self, h):
        return self.net(h)


def build_args():
    return argparse.Namespace(
        encoder_layers=15,
        encoder_embed_dim=512,
        encoder_ffn_embed_dim=2048,
        encoder_attention_heads=64,
        dropout=0.1,
        emb_dropout=0.1,
        attention_dropout=0.1,
        activation_dropout=0.0,
        pooler_dropout=0.0,
        max_seq_len=MAX_LEN,
        activation_fn="gelu",
        pooler_activation_fn="tanh",
        post_ln=False,
        masked_token_loss=-1.0,
        masked_coord_loss=-1.0,
        masked_dist_loss=-1.0,
        x_norm_loss=-1.0,
        delta_pair_repr_norm_loss=-1.0,
        mode="infer",
    )


def make_model(weights: str | None = None):
    args = build_args()
    model = ResidueUniMol(args, ResidueDictionary())
    if weights:
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        own = model.state_dict()
        compatible = {
            k: v for k, v in sd.items() if k in own and tuple(v.shape) == tuple(own[k].shape)
        }
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        print(
            json.dumps(
                {
                    "loaded_keys": len(compatible),
                    "checkpoint_keys": len(sd),
                    "missing_prefix": list(missing)[:12],
                }
            ),
            flush=True,
        )
    return model


def load_rows(data_root: str):
    root = Path(data_root)
    tr = np.load(root / "rows_v2.npz", allow_pickle=True)
    te = np.load(root / "test_rows_v2.npz", allow_pickle=True)

    def prep(z):
        seqs = [str(s) for s in z["seq"]]
        lens = np.asarray([min(len(s), MAX_LEN) for s in seqs], dtype=np.int64)
        tokens = np.zeros((len(seqs), MAX_LEN), dtype=np.int64)
        for i, s in enumerate(seqs):
            toks = [AA_TO_ID.get(a, 3) for a in s[:MAX_LEN]]
            tokens[i, : len(toks)] = toks
        coords = np.asarray(z["coords"][:, :MAX_LEN, :], dtype=np.float32)
        # center each pocket (UniMol NormalizeDataset only centers coordinates)
        for i, L in enumerate(lens):
            if L > 0:
                coords[i, :L] -= coords[i, :L].mean(0, keepdims=True)
            coords[i, L:] = 0.0
        fp = np.asarray(z["fp"], dtype=np.float32)
        fp_unit = fp / np.maximum(np.linalg.norm(fp, axis=1, keepdims=True), 1e-9) * math.sqrt(768)
        return {
            "tokens": tokens,
            "coords": coords,
            "lens": lens,
            "fp_unit": fp_unit.astype(np.float32),
            "is_dev": z["is_dev"].astype(bool) if "is_dev" in z.files else None,
        }

    return prep(tr), prep(te)


class BatchBuilder:
    def __init__(self, tokens, coords, target, lens):
        self.tokens = tokens
        self.coords = coords
        self.target = target
        self.lens = lens

    def __getitem__(self, idx):
        L = int(self.lens[idx].max())
        tok = self.tokens[idx, :L]
        coord = self.coords[idx, :L]
        tgt = self.target[idx]
        return tok, coord, tgt


def make_epoch_batches(tr_idx, lens, batch, world, rank, seed):
    rng = np.random.default_rng(seed)
    order = tr_idx[np.argsort(lens[tr_idx], kind="stable")]
    # Keep length-similar rows in the same block so padding is cheap, then
    # shuffle blocks and rows; finally split batches across ranks.
    block_size = batch * 16
    blocks = [order[i : i + block_size] for i in range(0, len(order), block_size)]
    rng.shuffle(blocks)
    batches = []
    for block in blocks:
        block = block.copy()
        rng.shuffle(block)
        for i in range(0, len(block), batch):
            batches.append(block[i : i + batch])
    return batches[rank::world]


def model_forward(model, tok, coord, tgt, device):
    tok = torch.from_numpy(tok).to(device)
    coord = torch.from_numpy(coord).to(device)
    et = tok.unsqueeze(-1) * 24 + tok.unsqueeze(-2)
    dist = torch.cdist(coord.float(), coord.float())
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred = model(tok, dist, coord, et)
    pred = F.normalize(pred.float(), dim=1) * math.sqrt(768)
    target = torch.from_numpy(tgt).to(device).float()
    cos = F.cosine_similarity(pred, target, dim=1).mean()
    loss = (1.0 - cos) + 0.1 * F.mse_loss(pred, target)
    return loss, cos.detach()


@torch.no_grad()
def evaluate(model, tokens, coords, target, indices, device, batch, world, rank):
    model.eval()
    idx = indices[rank::world]
    total, count = 0.0, 0
    order = idx[np.argsort(np.array([np.count_nonzero(tokens[i]) for i in idx]))]
    for start in range(0, len(order), batch):
        b = order[start : start + batch]
        L = int(max(np.count_nonzero(tokens[i]) for i in b))
        tok = torch.from_numpy(tokens[b, :L]).to(device)
        coord = torch.from_numpy(coords[b, :L]).to(device)
        et = tok.unsqueeze(-1) * 24 + tok.unsqueeze(-2)
        dist = torch.cdist(coord.float(), coord.float())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(tok, dist, coord, et)
        pred = F.normalize(pred.float(), dim=1) * math.sqrt(768)
        tgt = torch.from_numpy(target[b]).to(device).float()
        total += float(F.cosine_similarity(pred, tgt, dim=1).sum())
        count += len(b)
    t = torch.tensor([total, float(count)], device=device)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
    model.train()
    return float(t[0] / t[1].clamp(min=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "pamol-modlab/data"))
    ap.add_argument("--weights", default=str(Path.home() / "pamol-controlled-repro-v1/weights/pocket_pre_220816.pt"))
    ap.add_argument("--out", default=str(Path.home() / "pamol-controlled-repro-v1/unimol_res/checkpoints"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-dev", type=int, default=0)
    args = ap.parse_args()

    if "RANK" not in os.environ:
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29531"
        os.environ["LOCAL_RANK"] = "0"
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train, test = load_rows(args.data)
    tr_idx = np.flatnonzero(~train["is_dev"])
    va_idx = np.flatnonzero(train["is_dev"])
    if args.limit_train:
        tr_idx = tr_idx[: args.limit_train]
    if args.limit_dev:
        va_idx = va_idx[: args.limit_dev]
    model = make_model(args.weights).cuda(local_rank)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], find_unused_parameters=False
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = int(math.ceil(len(tr_idx) / (args.batch * world)))
    total_steps = max(args.epochs * steps_per_epoch, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    best = -2.0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        batches = make_epoch_batches(
            tr_idx, train["lens"], args.batch, world, rank, args.seed * 1000 + epoch
        )
        ep_loss, ep_cos, n_batches = 0.0, 0.0, 0
        for tok, coord, tgt in (BatchBuilder(train["tokens"], train["coords"], train["fp_unit"], train["lens"])[b] for b in batches):
            loss, cos = model_forward(model, tok, coord, tgt, local_rank)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            ep_cos += float(cos)
            n_batches += 1
        metrics = torch.tensor([ep_loss, ep_cos, float(n_batches)], device=local_rank)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        train_loss = float(metrics[0] / metrics[2].clamp(min=1))
        train_cos = float(metrics[1] / metrics[2].clamp(min=1))
        val_cos = evaluate(
            model.module,
            train["tokens"],
            train["coords"],
            train["fp_unit"],
            va_idx,
            local_rank,
            args.batch,
            world,
            rank,
        )
        if rank == 0:
            rec = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_cos": train_cos,
                "dev_cos": val_cos,
                "lr": sched.get_last_lr()[0],
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            with open(out / "history.json", "w") as f:
                json.dump(history, f, indent=1)
            print(json.dumps(rec), flush=True)
            if val_cos > best:
                best = val_cos
                torch.save(
                    {
                        "model": model.module.state_dict(),
                        "epoch": epoch + 1,
                        "dev_cos": val_cos,
                        "train_loss": train_loss,
                        "args": vars(args),
                    },
                    out / "best.pt",
                )
        dist.barrier()
    if rank == 0:
        torch.save(
            {
                "model": model.module.state_dict(),
                "epoch": args.epochs,
                "dev_cos": best,
                "args": vars(args),
            },
            out / "last.pt",
        )
        print(json.dumps({"done": True, "best_dev_cos": best, "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

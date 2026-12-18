#!/usr/bin/env python3
"""Fit the PAMol HGNN/MCF reconstruction or a controlled Concat+MLP fusion."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pmlab.mcf import HGNN, MCF


class Conditioner(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.hgnn = HGNN()
        if mode == "b0":
            self.mcf = MCF()
        else:
            self.mcf = ConcatMLP()
        self.mol_supervision = nn.Linear(768, 512)

    def forward(self, graphs, seq):
        ph = torch.stack([self.hgnn(x, g) for x, g in graphs])
        fp = self.mcf(ph, seq)
        return ph, fp, self.mol_supervision(fp)


class ConcatMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1536, 1024), nn.GELU(), nn.Linear(1024, 768))

    def forward(self, ph, ps):
        return self.net(torch.cat([ph, ps], dim=-1))


class Rows:
    def __init__(self, source, graph_root):
        self.graph_root = graph_root
        self.source = source
        with np.load(source / "rows_v2.npz", allow_pickle=True) as data:
            self.seq = data['ps'].astype(np.float32, copy=False)
            self.latent = data['latent'].astype(np.float32, copy=False)
            self.graph_ids = data['graph_index'].astype(np.int64, copy=False)
            self.lengths = data['lens']
            groups, is_dev = data['group'], data['is_dev'].astype(bool, copy=False)
        self.train = np.flatnonzero(~is_dev)
        self.dev = np.flatnonzero(is_dev)
        split_id = hashlib.sha256()
        for array in (self.graph_ids, groups.astype(np.int64), is_dev):
            split_id.update(np.ascontiguousarray(array).tobytes())
        self.split_sha256 = split_id.hexdigest()
        if len(self.train) != 47355 or len(self.dev) != 5913:
            raise ValueError(f"Unexpected official row split {len(self.train)}/{len(self.dev)}")
        if set(groups[self.train]) & set(groups[self.dev]):
            raise ValueError("Training and dev target groups overlap")
        if self.seq.shape != (53268, 768) or self.latent.shape != (53268, 512):
            raise ValueError("Unexpected official feature/latent shape")
        if not (np.isfinite(self.seq).all() and np.isfinite(self.latent).all()):
            raise ValueError("Nonfinite official feature or latent")

    def batch(self, split, ids, device, seq=None, graph_ids=None, lengths=None):
        seq = self.seq if seq is None else seq
        graph_ids = self.graph_ids if graph_ids is None else graph_ids
        lengths = self.lengths if lengths is None else lengths
        graphs = []
        for i in ids:
            filename = self.graph_root / split / f'{graph_ids[i]:06d}.npz'
            with np.load(filename) as graph:
                x, g = graph['x'], graph['g']
            n = int(lengths[i])
            if n < 1 or x.shape != (n, 34) or g.shape != (n, n):
                raise ValueError(f"Graph dimensions disagree with row {i}: {filename}")
            graphs.append((torch.from_numpy(x).to(device=device, dtype=torch.float32),
                           torch.from_numpy(g).to(device=device, dtype=torch.float32)))
        return graphs, torch.from_numpy(seq[ids]).to(device)


def latent_loss(prediction, target):
    p = F.normalize(prediction.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    return 1 - (p * t).sum(-1).mean() + F.mse_loss(p, t)


def write_checkpoint(path, payload):
    temp = path.with_suffix('.partial')
    torch.save(payload, temp)
    os.replace(temp, path)


@torch.no_grad()
def validate(model, rows, ids, batch_size, device):
    model.eval()
    total = 0.0
    for start in range(0, len(ids), batch_size):
        chunk = ids[start:start + batch_size]
        _, _, prediction = model(*rows.batch('train', chunk, device))
        target = torch.from_numpy(rows.latent[chunk]).to(device)
        total += float(latent_loss(prediction, target)) * len(chunk)
    return total / len(ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path.home() / 'pamol-modlab/data')
    ap.add_argument('--graph-root', type=Path, default=Path.home() / 'bwm-pamol/r3/fields_pfull/hgnn_graphs')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--mode', choices=('b0', 'd4'), default='b0')
    ap.add_argument('--b0', type=Path, help='Clean B0 conditioner checkpoint used to freeze HGNN for D4')
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=2024)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--benchmark-steps', type=int, default=0)
    args = ap.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.benchmark_steps < 0:
        ap.error('epochs must be positive, batch-size >= 2, benchmark-steps nonnegative')
    if bool(args.b0) != (args.mode == 'd4'):
        ap.error('--b0 is required for D4 and is accepted only for D4')

    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / 'latest.pt'
    best = args.output / 'best.pt'
    if not args.benchmark_steps and (latest.exists() or best.exists()) and not args.resume:
        raise FileExistsError('Existing conditioner run. Use --resume or a new output directory.')
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    rows = Rows(args.source, args.graph_root)
    model = Conditioner(args.mode).to(args.device)
    if args.b0:
        ck = torch.load(args.b0, map_location='cpu', weights_only=True)
        source_cfg = ck['config']
        if (source_cfg['mode'] != 'b0' or source_cfg['source'] != str(args.source.resolve())
                or source_cfg['graphs'] != str(args.graph_root.resolve())
                or source_cfg.get('split_sha256', rows.split_sha256) != rows.split_sha256):
            raise ValueError('D4 requires a B0 conditioner trained on this official split')
        model.hgnn.load_state_dict({k.removeprefix('hgnn.'): v for k, v in ck['model'].items()
                                    if k.startswith('hgnn.')}, strict=True)
        model.hgnn.requires_grad_(False)
        del ck
    fitted = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(fitted, lr=args.lr, fused=args.device.startswith('cuda'))
    config = {'mode': args.mode, 'train_rows': len(rows.train), 'dev_rows': len(rows.dev),
              'source': str(args.source.resolve()), 'graphs': str(args.graph_root.resolve()),
              'split_sha256': rows.split_sha256,
              'seed': args.seed, 'lr': args.lr, 'batch_size': args.batch_size,
              'b0_checkpoint': str(args.b0.resolve()) if args.b0 else None,
              'objective': 'normalized DDC paired regression; frozen TAPE; fitted without test or dev gradients'}
    start_epoch, best_loss = 0, float('inf')
    if args.resume:
        ck = torch.load(latest, map_location='cpu', weights_only=True)
        if {'split_sha256': rows.split_sha256, **ck['config']} != config:
            raise ValueError('Resume settings disagree with saved configuration')
        model.load_state_dict(ck['model'], strict=True)
        optimizer.load_state_dict(ck['optimizer'])
        start_epoch, best_loss = ck['epoch'], ck['best_dev_loss']
        del ck
    print(json.dumps({**config, 'benchmark_steps': args.benchmark_steps}), flush=True)
    for epoch in range(start_epoch, args.epochs):
        torch.manual_seed(args.seed + epoch)
        ids = np.random.default_rng(args.seed + epoch).permutation(rows.train)
        # Merge a final singleton into its preceding batch to retain all official rows.
        ends = list(range(args.batch_size, len(ids), args.batch_size)) + [len(ids)]
        if len(ids) - ends[-2] == 1:
            del ends[-2]
        model.train()
        if args.b0:
            model.hgnn.eval()
        start, loss_sum, t0 = 0, 0.0, time.monotonic()
        for step, end in enumerate(ends, 1):
            chunk = ids[start:end]
            target = torch.from_numpy(rows.latent[chunk]).to(args.device)
            optimizer.zero_grad(set_to_none=True)
            _, _, prediction = model(*rows.batch('train', chunk, args.device))
            loss = latent_loss(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fitted, 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(chunk)
            start = end
            if step == 1 or step % 100 == 0 or step == args.benchmark_steps:
                print(json.dumps({'epoch': epoch + 1, 'batch': step, 'rows': end,
                                  'loss': loss_sum / end, 'elapsed_s': time.monotonic() - t0}), flush=True)
            if step == args.benchmark_steps:
                return
        dev_loss = validate(model, rows, rows.dev, args.batch_size, args.device)
        payload = {'config': config, 'model': model.state_dict(), 'epoch': epoch + 1}
        if dev_loss < best_loss:
            best_loss = dev_loss
            write_checkpoint(best, {**payload, 'dev_loss': dev_loss})
        write_checkpoint(latest, {**payload, 'optimizer': optimizer.state_dict(), 'best_dev_loss': best_loss})
        print(json.dumps({'epoch': epoch + 1, 'train_loss': loss_sum / len(ids), 'dev_loss': dev_loss,
                          'best_dev_loss': best_loss, 'elapsed_s': time.monotonic() - t0}), flush=True)


if __name__ == '__main__':
    main()

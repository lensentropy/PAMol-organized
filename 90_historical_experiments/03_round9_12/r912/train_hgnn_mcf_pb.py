"""Dual-critic HGNN+MCF+G1 with row-aligned ProteinBERT-768.

Key alignment: proteinbert_train_768.npy is indexed by rows_v2.npz['graph_index'];
test uses proteinbert_test_768.npy indexed by test_graph_index. This is the
official ProteinBERT feature file, not the unaligned positional join.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from pmlab.data import RowData
from pmlab.models import DeepMLPGenerator, SupervisedCritic, Critic
from r912.train_hgnn_mcf import MCF
from r912.train_hgnn_mcf_dual import gp


def load_train(r):
    pb = np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_train_768.npy', mmap_mode='r')
    gi = r.pockets.graph_index.astype(np.int64)
    return np.asarray(pb[gi], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--n-critic', type=int, default=2)
    ap.add_argument('--out', default='/home/jiangtao/pamol-round912/checkpoints/hgnn_mcf_pb')
    ap.add_argument('--device', default='cuda'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    r = RowData('/home/jiangtao/pamol-modlab/data'); tr = np.flatnonzero(~r.is_dev)
    seq_all = load_train(r)
    mcf = MCF(seq_dim=768).to(a.device); g = DeepMLPGenerator('concat', cond_dim=512).to(a.device)
    du = Critic(512).to(a.device); dc = SupervisedCritic(512).to(a.device)
    opt_g = torch.optim.AdamW(list(mcf.parameters()) + list(g.parameters()), lr=a.lr, weight_decay=1e-4)
    opt_d = torch.optim.Adam(list(du.parameters()) + list(dc.parameters()), lr=a.lr, betas=(0.5, 0.999))
    t0 = time.time(); hist = []; print(json.dumps({'seq_dim': 768, 'n': len(seq_all), 'mcf': sum(p.numel() for p in mcf.parameters())}), flush=True)
    for ep in range(1, a.epochs + 1):
        mcf.train(); g.train(); du.train(); dc.train(); ls = []; rng = np.random.default_rng(a.seed + ep); order = rng.permutation(tr)
        for k in range(0, len(order) - a.batch + 1, a.batch):
            idx = order[k:k + a.batch]; b = r.pockets.graph_batch(idx, a.device)
            seq = torch.from_numpy(seq_all[idx]).to(a.device); x = torch.from_numpy(r.x_z[idx]).to(a.device)
            with torch.no_grad():
                c0 = mcf(b['x'], b['g'], b['mask'], seq)
            for _ in range(a.n_critic):
                z = torch.randn(len(idx), 512, device=a.device); fake = g(z, c0).detach()
                opt_d.zero_grad(set_to_none=True)
                s_real = 0.5 * (du(x) + dc(x, c0)); s_fake = 0.5 * (du(fake) + dc(fake, c0))
                l_d = s_fake.mean() - s_real.mean() + 10.0 * gp(lambda xx, cc: 0.5 * (du(xx) + dc(xx, cc)), x, fake, c0)
                l_d.backward(); opt_d.step()
            opt_g.zero_grad(set_to_none=True)
            c = mcf(b['x'], b['g'], b['mask'], seq); z = torch.randn(len(idx), 512, device=a.device); fake = g(z, c)
            s_fake = 0.5 * (du(fake) + dc(fake, c))
            cn = F.normalize(c, dim=-1); xn = F.normalize(x, dim=-1)
            align = F.cross_entropy(cn @ xn.T / 0.07, torch.arange(len(idx), device=a.device))
            d2 = ((fake[:, None] - x[None]) ** 2).sum(-1); bw = d2.median().clamp(min=1e-6)
            k = lambda a, b: torch.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / bw)
            mmd = k(fake, fake).mean() + k(x, x).mean() - 2 * k(fake, x).mean()
            loss = -s_fake.mean() + 0.5 * align + 0.5 * mmd
            loss.backward(); torch.nn.utils.clip_grad_norm_(list(mcf.parameters()) + list(g.parameters()), 5.0); opt_g.step()
            ls.append(float(loss.detach()))
        rec = {'epoch': ep, 'loss': float(np.mean(ls)), 'minutes': round((time.time() - t0) / 60, 2)}; hist.append(rec); print(json.dumps(rec), flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({'mcf': mcf.state_dict(), 'g': g.state_dict(), 'args': vars(a), 'seq_dim': 768, 'history': hist}, out / 'hgnn_mcf_g1.pt')
    print('DONE', flush=True)

if __name__ == '__main__': main()


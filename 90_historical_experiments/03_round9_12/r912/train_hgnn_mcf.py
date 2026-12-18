"""Shared HGNN + MCF condition encoder + G1, reimplemented from scratch.

The official release never trained MCF and never exposed condition_MLE weights;
this is our shared trainable replacement:
  pocket graph -> shared HGNN -> struct embedding
  ESM2 pocket sequence -> sequence embedding
  MCF cross-fusion -> 512-d condition
  condition_MLE -> G1 condition; G1 + conditional critic trained jointly.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from pmlab.data import RowData
from pmlab.models import DeepMLPGenerator, SupervisedCritic


def norm_adj(g):
    a = g.clamp(min=0) + torch.eye(g.size(-1), device=g.device)[None]
    return a / a.sum(-1, keepdim=True).clamp(min=1)


class HGNNLayer(nn.Module):
    def __init__(self, cin, cout):
        super().__init__(); self.lin = nn.Linear(cin, cout)
    def forward(self, x, g, mask):
        h = torch.bmm(norm_adj(g), x)
        h = F.relu(self.lin(h))
        return h * mask[..., None]


class HGNN(nn.Module):
    def __init__(self, cin=34, hid=128, cout=384):
        super().__init__(); self.l1 = HGNNLayer(cin, hid); self.l2 = HGNNLayer(hid, cout)
    def forward(self, x, g, mask):
        h = self.l1(x, g, mask); h = self.l2(h, g, mask)
        return (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)


class MCF(nn.Module):
    def __init__(self, seq_dim=640, d=384, cond=512):
        super().__init__(); self.hgnn = HGNN(cout=d); self.seq = nn.Sequential(nn.LayerNorm(seq_dim), nn.Linear(seq_dim, d))
        self.fuse = nn.Sequential(nn.Linear(3 * d, cond), nn.LayerNorm(cond), nn.GELU(), nn.Linear(cond, cond))
        self.cond_mle = nn.Sequential(nn.LayerNorm(cond), nn.Linear(cond, cond))
    def forward(self, x, g, mask, seq):
        s = self.hgnn(x, g, mask); q = self.seq(seq)
        return self.cond_mle(self.fuse(torch.cat([s, q, s * q], -1)))


def gp(d, real, fake, c):
    a = torch.rand(real.size(0), 1, device=real.device)
    x = (a * real + (1 - a) * fake).requires_grad_(True)
    out = d(x, c)
    grad = torch.autograd.grad(out.sum(), x, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--out', default='/home/jiangtao/pamol-round912/checkpoints/hgnn_mcf')
    ap.add_argument('--device', default='cuda'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    r = RowData('/home/jiangtao/pamol-modlab/data', 'esm2_640'); tr = np.flatnonzero(~r.is_dev)
    seq_all = r.pockets.caches['esm2_640'][0]
    mcf = MCF().to(a.device); g = DeepMLPGenerator('concat', cond_dim=512).to(a.device); d = SupervisedCritic(512).to(a.device)
    opt_g = torch.optim.AdamW(list(mcf.parameters()) + list(g.parameters()), lr=a.lr, weight_decay=1e-4)
    opt_d = torch.optim.Adam(d.parameters(), lr=a.lr, betas=(0.5, 0.999))
    t0 = time.time(); hist = []; print(json.dumps({'params_mcf': sum(p.numel() for p in mcf.parameters()), 'params_g': sum(p.numel() for p in g.parameters())}), flush=True)
    for ep in range(1, a.epochs + 1):
        mcf.train(); g.train(); d.train(); ls = []; rng = np.random.default_rng(a.seed + ep)
        order = rng.permutation(tr)
        for k in range(0, len(order) - a.batch + 1, a.batch):
            idx = order[k:k + a.batch]; b = r.pockets.graph_batch(idx, a.device)
            seq = torch.from_numpy(seq_all[idx]).to(a.device); x = torch.from_numpy(r.x_z[idx]).to(a.device)
            c = mcf(b['x'], b['g'], b['mask'], seq); c_det = c.detach(); z = torch.randn(len(idx), 512, device=a.device)
            fake = g(z, c_det).detach()
            # critic
            opt_d.zero_grad(set_to_none=True)
            l_d = F.binary_cross_entropy_with_logits(d(x, c_det), torch.ones(len(idx),1,device=a.device)) + F.binary_cross_entropy_with_logits(d(fake, c_det), torch.zeros(len(idx),1,device=a.device)) + 10.0 * gp(d, x, fake, c_det)
            l_d.backward(); opt_d.step()
            # generator + MCF
            opt_g.zero_grad(set_to_none=True); z = torch.randn(len(idx), 512, device=a.device)
            fake = g(z, c)
            adv = F.binary_cross_entropy_with_logits(d(fake, c), torch.ones(len(idx),1,device=a.device))
            cn = F.normalize(c, dim=-1); xn = F.normalize(x, dim=-1)
            logits = cn @ xn.T / 0.07; align = F.cross_entropy(logits, torch.arange(len(idx), device=a.device))
            loss = adv + 0.5 * align
            loss.backward(); torch.nn.utils.clip_grad_norm_(list(mcf.parameters()) + list(g.parameters()), 5.0); opt_g.step()
            ls.append(float(loss.detach()))
        rec = {'epoch': ep, 'loss': float(np.mean(ls)), 'minutes': round((time.time() - t0) / 60, 2)}; hist.append(rec); print(json.dumps(rec), flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({'mcf': mcf.state_dict(), 'g': g.state_dict(), 'args': vars(a), 'history': hist}, out / 'hgnn_mcf_g1.pt')
    print('DONE', flush=True)

if __name__ == '__main__': main()





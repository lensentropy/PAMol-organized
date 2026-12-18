"""Frozen S1 matcher guidance smoke on G1 latents; no decode in the loop."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch
from pmlab.data import RowData
from pmlab.models import make_generator
from r912.matching_models import MatchingNet

def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda'
    rows = RowData('/home/jiangtao/pamol-modlab/data')
    g = torch.load('/home/jiangtao/pamol-modlab/checkpoints/gen_g1_mlp.pt', map_location='cpu', weights_only=False)
    gen = make_generator('g1', 'mlp').to(dev)
    gen.load_state_dict(g.get('ema', g['model'])); gen.eval()
    for p in gen.parameters(): p.requires_grad_(True)
    m = MatchingNet('s1').to(dev)
    mc = torch.load('/home/jiangtao/pamol-round912/checkpoints/matching_s1_multi.pt', map_location='cpu', weights_only=False)
    m.load_state_dict(mc['model']); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    tr = np.flatnonzero(~rows.is_dev)
    rng = np.random.default_rng(0)
    idx = rng.choice(tr, size=64, replace=False)
    cond = torch.from_numpy(rows.cond[idx]).to(dev)
    seq = torch.from_numpy(rows.pockets.caches['esm2_640'][0][idx]).to(dev)
    z = torch.randn(len(idx), 512, device=dev, generator=torch.Generator(device=dev).manual_seed(7))
    out = gen(z, cond)
    # correct pocket scores
    s_pos = m(seq, out)
    # negative pockets: rotate rows but keep each latent (fixed x, wrong pocket)
    neg = torch.roll(torch.arange(len(idx)), 1)
    s_neg = m(seq[neg], out)
    logits = torch.stack([s_pos, s_neg], 1)
    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(idx), dtype=torch.long, device=dev))
    gen.zero_grad(set_to_none=True); loss.backward()
    def gnorm(module):
        return float(sum(float(p.grad.norm(2)**2) for p in module.parameters() if p.grad is not None)**0.5)
    before = {k: v.detach().clone() for k, v in gen.named_parameters()}
    opt = torch.optim.SGD(gen.parameters(), lr=1e-4)
    opt.step()
    delta = float(sum(float((v.detach()-before[k]).norm(2)**2) for k,v in gen.named_parameters())**0.5)
    report = dict(n=len(idx), cond_loss=float(loss.detach()), gen_grad_norm=gnorm(gen),
                  matcher_grad_norm=gnorm(m), param_delta_after_one_step=delta,
                  s_pos_mean=float(s_pos.mean()), s_neg_mean=float(s_neg.mean()),
                  s_gap=float((s_pos - s_neg).mean()), matcher_frozen=all(not p.requires_grad for p in m.parameters()),
                  note='no decode in loop; frozen matcher, generator latent differentiable')
    print(json.dumps(report, indent=1))
    Path('/home/jiangtao/pamol-round912/results/matcher_guidance_smoke.json').write_text(json.dumps(report, indent=1))
if __name__ == '__main__': main()


"""Benchmark one training step of the paper-faithful path (HGNN + MCF + GAN)."""
import time
from pathlib import Path

import numpy as np
import torch

import sys

sys.path.insert(0, "/root/autodl-tmp/work")
from train_paper_gan import HGNN, MCF, Generator, Critic, load_batch, gradient_penalty  # noqa: E402

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
ad = np.load(W / "adapter_data/train.npz")
feat_row = ad["feat_row"]
tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
lig = np.load(W / "official_space/train_latents.npy", mmap_mode="r").reshape(-1, 512)
gdir = FEAT / "hgnn_graphs/train"
device = "cuda"

hgnn, mcf, G = HGNN().to(device), MCF().to(device), Generator().to(device)
D, SD = Critic(512).to(device), Critic(1024).to(device)
params = list(hgnn.parameters()) + list(mcf.parameters()) + list(G.parameters())
optG = torch.optim.Adam(params, 1e-4, betas=(0.5, 0.9))
optD = torch.optim.Adam(list(D.parameters()) + list(SD.parameters()), 2e-4, betas=(0.5, 0.9))

for batch in (4, 8, 16):
    rows = [(int(i), int(feat_row[i])) for i in range(batch)]
    X, Gg, M, Ps, real = load_batch(rows, feat_row, tape, gdir, lig, device)
    # warmup
    ph = hgnn(X, Gg, M); cond = mcf(ph, Ps)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        ph = hgnn(X, Gg, M)
        cond = mcf(ph, Ps)
        cond_d = cond.detach()
        z = torch.randn(batch, 512, device=device)
        fake = G(z, cond_d).detach()
        loss_d = (D(fake).mean() - D(real).mean()) + \
                 (SD(torch.cat([fake, cond_d], 1)).mean() - SD(torch.cat([real, cond_d], 1)).mean()) + \
                 10.0 * (gradient_penalty(D, real, fake, device) +
                         gradient_penalty(SD, torch.cat([real, cond_d], 1),
                                          torch.cat([fake, cond_d], 1), device))
        optD.zero_grad(set_to_none=True); loss_d.backward(); optD.step()
        z = torch.randn(batch, 512, device=device)
        fake = G(z, cond)
        loss_g = -D(fake).mean() - SD(torch.cat([fake, cond], 1)).mean()
        optG.zero_grad(set_to_none=True); loss_g.backward(); optG.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 3
    print(f"batch {batch:>2}: {dt:.3f} s/step | mem {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    torch.cuda.reset_peak_memory_stats()

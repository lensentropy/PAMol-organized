"""Gradient-flow diagnostic: E0 MCF path vs UniMol bypass path.

The scalar is the frozen G0 generator objective with its original critics.
We compare how much gradient reaches the fusion-path inputs (ph, ps) versus
the UniMol residue encoder when the same generator objective is used.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pmlab.mcf import load_frozen_mcf
from pmlab.models import OriginalCritic, make_generator
from unimol_res.train_residue_unimol import load_rows, make_model


def main():
    device = torch.device("cuda")
    n = 16
    te = np.load("/home/jiangtao/pamol-modlab/data/test_rows_v2.npz", allow_pickle=True)
    ph = torch.from_numpy(te["ph"][:n].astype(np.float32)).to(device).requires_grad_(True)
    ps = torch.from_numpy(te["ps"][:n].astype(np.float32)).to(device).requires_grad_(True)
    hggn, mcf = load_frozen_mcf(
        "/home/jiangtao/bwm-pamol/r3/fields_pfull/hgnn_mcf_full_latest.pth", device=device
    )
    for module in (hggn, mcf):
        for p in module.parameters():
            p.requires_grad_(False)

    ck = torch.load(
        "/dev/shm/jiangtao_pamol_controlled_v1/checkpoints/ORIG-B0/gen_g0_mlp.pt",
        map_location="cpu",
        weights_only=False,
    )
    g = make_generator(ck["name"], ck["cond"]).to(device)
    g.load_state_dict(ck["ema"])
    g.eval()
    d = OriginalCritic(conditional=False).to(device)
    d.load_state_dict(ck["critic"])
    d.eval()
    sd = OriginalCritic(conditional=True).to(device)
    sd.load_state_dict(ck["sd"])
    sd.eval()
    for module in (g, d, sd):
        for p in module.parameters():
            p.requires_grad_(False)
    zgen = torch.Generator(device=device).manual_seed(12345)
    z = torch.randn(n, 512, device=device, generator=zgen)

    def gen_loss(c):
        fake = g(z, c)
        return -((d(fake) + sd(fake, c)) / 2.0).mean()

    # E0 MCF path.
    m = mcf(ph, ps)
    c_e0 = F.normalize(m, dim=1) * math.sqrt(768)
    loss_e0 = gen_loss(c_e0)
    g_c_e0, g_ph, g_ps = torch.autograd.grad(
        loss_e0, (c_e0, ph, ps), retain_graph=False
    )
    e0 = {
        "loss": float(loss_e0.detach()),
        "cond_grad_norm": float(g_c_e0.norm(dim=1).mean()),
        "ph_grad_norm": float(g_ph.norm(dim=1).mean()),
        "ps_grad_norm": float(g_ps.norm(dim=1).mean()),
        "ph_grad_over_cond": float(g_ph.norm(dim=1).mean() / g_c_e0.norm(dim=1).mean()),
        "ps_grad_over_cond": float(g_ps.norm(dim=1).mean() / g_c_e0.norm(dim=1).mean()),
    }

    # UniMol bypass path.
    train, test = load_rows("/home/jiangtao/pamol-modlab/data")
    u_model = make_model(None).to(device)
    u_ck = torch.load(
        "/home/jiangtao/pamol-controlled-repro-v1/unimol_res/checkpoints/best.pt",
        map_location="cpu",
        weights_only=False,
    )
    u_model.load_state_dict(u_ck["model"], strict=True)
    u_model.eval()
    tok = torch.from_numpy(test["tokens"][:n]).to(device)
    coord = torch.from_numpy(test["coords"][:n]).to(device)
    L = int(test["lens"][:n].max())
    tok = tok[:, :L]
    coord = coord[:, :L]
    et = tok.unsqueeze(-1) * 24 + tok.unsqueeze(-2)
    pm = torch.cdist(coord.float(), coord.float())
    for p in u_model.parameters():
        p.requires_grad_(True)
    c_u = u_model(tok, pm, coord, et)
    c_u = F.normalize(c_u.float(), dim=1) * math.sqrt(768)
    loss_u = gen_loss(c_u)
    c_u.retain_grad()
    g_c_u = torch.autograd.grad(loss_u, c_u, retain_graph=True)[0]
    u_model.zero_grad(set_to_none=True)
    loss_u.backward()
    param_sq = 0.0
    for p in u_model.parameters():
        if p.grad is not None:
            param_sq += float(p.grad.detach().pow(2).sum())
    u = {
        "loss": float(loss_u.detach()),
        "cond_grad_norm": float(g_c_u.norm(dim=1).mean()),
        "param_grad_norm": math.sqrt(param_sq),
        "embedding_grad_norm": float(u_model.embed_tokens.weight.grad.norm())
        if u_model.embed_tokens.weight.grad is not None
        else None,
    }
    out = {"n_rows": n, "e0_mcf_path": e0, "unimol_bypass_path": u}
    print(json.dumps(out, indent=1))
    Path("/home/jiangtao/pamol-controlled-repro-v1/unimol_res/gradient_diag.json").write_text(
        json.dumps(out, indent=1)
    )


if __name__ == "__main__":
    main()

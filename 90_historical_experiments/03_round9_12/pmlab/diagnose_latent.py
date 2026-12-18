#!/usr/bin/env python3
"""D5: real vs generated latent distribution diagnostics."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def mmd(x,y,seed=0):
    rng=np.random.default_rng(seed)
    x=x[rng.choice(len(x),min(512,len(x)),replace=False)].astype(np.float64)
    y=y[rng.choice(len(y),min(512,len(y)),replace=False)].astype(np.float64)
    z=x[:min(512,len(x))]
    bw=float(np.median(((z[:,None]-z[None])**2).sum(-1)[np.triu_indices(len(z),1)]))+1e-6
    k=lambda a,b: np.exp(-((a[:,None]-b[None])**2).sum(-1)/bw)
    return float(k(x,x).mean()+k(y,y).mean()-2*k(x,y).mean())

def diag(gen,real):
    n=min(len(gen),len(real))
    # nearest real neighbour, chunked
    nn=[]; cover=[]
    r=real[np.random.default_rng(0).choice(len(real),min(2048,len(real)),replace=False)]
    for s in range(0,len(gen),512):
        g=gen[s:s+512]
        d=((g[:,None]-r[None])**2).sum(-1)
        nn.append(np.sqrt(d.min(1)))
    nn=np.concatenate(nn)
    # coverage: each real test point's distance to nearest generated
    gs=gen[np.random.default_rng(1).choice(len(gen),min(2048,len(gen)),replace=False)]
    for s in range(0,len(real),256):
        rr=real[s:s+256]
        d=((rr[:,None]-gs[None])**2).sum(-1)
        cover.append(np.sqrt(d.min(1)))
    cover=np.concatenate(cover)
    mu=gen.mean(0); cov=np.cov(gen,rowvar=False)
    return dict(n=int(len(gen)),norm_mean=float(np.linalg.norm(gen,axis=1).mean()),
                real_norm_mean=float(np.linalg.norm(real,axis=1).mean()),
                mean_l2=float(np.linalg.norm(mu-real.mean(0))),
                std_l2=float(np.linalg.norm(gen.std(0)-real.std(0))),
                cov_fro=float(np.linalg.norm(cov-np.cov(real,rowvar=False))),
                mmd2=mmd(gen,real),nn_dist_mean=float(nn.mean()),nn_dist_median=float(np.median(nn)),
                coverage_dist_mean=float(cover.mean()),coverage_frac_2=float((cover<2).mean()),
                effective_rank=float(np.exp(-(lambda p: (p*np.log(p+1e-12)).sum())((lambda e: e/e.sum())(np.linalg.eigvalsh(cov).clip(0))))))

ap=argparse.ArgumentParser();ap.add_argument('--gen',required=True);ap.add_argument('--real',required=True);ap.add_argument('--out',required=True)
a=ap.parse_args();g=np.load(a.gen).astype(np.float32);r=np.load(a.real).astype(np.float32)
res=diag(g,r);Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(res,indent=1));print(json.dumps(res,indent=1))

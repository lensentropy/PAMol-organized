#!/usr/bin/env python3
"""Quantify latent change under correct/wrong/zero pocket condition with fixed z."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

ap=argparse.ArgumentParser()
ap.add_argument('--root',required=True,help='results directory')
ap.add_argument('--prefix',required=True)
ap.add_argument('--out',required=True)
a=ap.parse_args(); root=Path(a.root)
def load(mode):
    return np.load(root/f'{a.prefix}_{mode}_test100'/'latents.npy').astype(np.float64)
c,w,n=load('correct'),load('wrong'),load('none')
def stat(x,y):
    nx=np.linalg.norm(x,axis=1); ny=np.linalg.norm(y,axis=1)
    cos=(x*y).sum(1)/(nx*ny+1e-12)
    rel=np.linalg.norm(x-y,axis=1)/np.maximum(nx,1e-12)
    return dict(cos_mean=float(cos.mean()),cos_std=float(cos.std()),rel_l2_mean=float(rel.mean()),rel_l2_median=float(np.median(rel)))
res={'correct_vs_wrong':stat(c,w),'correct_vs_none':stat(c,n),'wrong_vs_none':stat(w,n),
     'n':int(len(c)),'norm_correct':float(np.linalg.norm(c,axis=1).mean()),
     'norm_wrong':float(np.linalg.norm(w,axis=1).mean()),'norm_none':float(np.linalg.norm(n,axis=1).mean())}
Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(res,indent=1));print(json.dumps(res,indent=1))


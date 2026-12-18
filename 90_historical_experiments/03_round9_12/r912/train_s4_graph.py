#!/usr/bin/env python3
"""S4 graph-token cross-attention: train/eval with per-pocket graph tokens (not pooled fallback)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from r912.matching_models import MatchingNet, info_nce
from r912.pairs import PairData
from r912.train_matching import auroc, pr_auc


class DS(torch.utils.data.Dataset):
    def __init__(self, p, idx): self.p=p; self.idx=np.asarray(idx)
    def __len__(self): return len(self.idx)
    def __getitem__(self,k):
        i=int(self.idx[k]); rng=np.random.default_rng(1000003+i)
        return i, self.p.sample_negative(i,rng,False)


def collate(b): return [x[0] for x in b], [x[1] for x in b]


@torch.no_grad()
def eval_dev(m,p,n_neg=5,bs=32):
    pos,neg,_=p.fixed_eval(n_neg=n_neg,seed=0); y=[]; s=[]
    for k in range(0,len(pos),bs):
        ii=pos[k:k+bs]; b=p.batch(ii,graph=True); sp=m(b['seq'],b['mol'],b['graph']).cpu().numpy()
        for i,sc in zip(ii,sp):
            cand=neg[pos.index(i)]; y.append(1); s.append(float(sc))
            bb=p.batch(cand,graph=True); sn=m(bb['seq'],bb['mol'],bb['graph']).cpu().numpy()
            y += [0]*len(cand); s += sn.tolist()
    return dict(auroc=auroc(y,s),pr_auc=pr_auc(y,s),n_pos=len(pos),n_neg=len(s)-len(pos))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='/home/jiangtao/pamol-modlab/data')
    ap.add_argument('--out',default='/home/jiangtao/pamol-round912/checkpoints')
    ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--max-steps',type=int,default=0)
    args=ap.parse_args()
    p=PairData(args.data); dl=DataLoader(DS(p,p.train_idx),batch_size=args.batch,shuffle=True,collate_fn=collate,drop_last=True)
    m=MatchingNet('s4').to(args.device); opt=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=1e-4)
    print(json.dumps({'n_train':len(p.train_idx),'params':sum(x.numel() for x in m.parameters())}),flush=True)
    t0=time.time(); hist=[]
    for ep in range(1,args.epochs+1):
        m.train(); ls=[]
        for pos,neg in dl:
            bp=p.batch(pos,graph=True); bn=p.batch(neg,graph=True)
            sp=m(bp['seq'],bp['mol'],bp['graph']); sn=m(bn['seq'],bn['mol'],bn['graph'])
            loss=info_nce(sp[:,None],sn[:,None],0.07) if False else -torch.log_softmax(torch.stack([sp,sn],1),1)[:,0].mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.0); opt.step()
            ls.append(float(loss.detach()))
            if args.max_steps and len(ls)>=args.max_steps: break
        rec={'epoch':ep,'loss':float(np.mean(ls)),'minutes':round((time.time()-t0)/60,2)}; hist.append(rec); print(json.dumps(rec),flush=True)
    met=eval_dev(m,p,5)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({'kind':'s4','graph_tokens':True,'model':m.state_dict(),'metrics':met,'args':vars(args),'history':hist},out/'matching_s4_graph.pt')
    (out/'matching_s4_graph.json').write_text(json.dumps(met,indent=1)); print(json.dumps(met,indent=1),flush=True)

if __name__=='__main__': main()


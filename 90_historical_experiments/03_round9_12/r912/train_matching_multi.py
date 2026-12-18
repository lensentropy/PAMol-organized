#!/usr/bin/env python3
"""S1 multi-positive supervised contrastive matching (group positives, hard negatives)."""
from __future__ import annotations

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .matching_models import MatchingNet
from .pairs import PairData
from .train_matching import auroc, pr_auc


class MultiDataset(Dataset):
    def __init__(self, pairs, idx, max_pos=3, n_neg=4, seed=0, hard=None):
        self.p = pairs; self.idx = np.asarray(idx); self.max_pos=max_pos; self.n_neg=n_neg; self.seed=seed; self.hard=hard
    def __len__(self): return len(self.idx)
    def __getitem__(self, k):
        i=int(self.idx[k]); rng=np.random.default_rng(self.seed*1000003+i)
        same=[j for j in self.p._by_group.get(int(self.p.group[i]),[]) if j!=i and self.p.smiles[j]!=self.p.smiles[i]][:self.max_pos]
        pos=[i]+same
        neg=list(self.hard[k]) if self.hard is not None else []
        for _ in range(50):
            j=int(rng.choice(self.p.train_idx))
            if self.p.group[j]!=self.p.group[i] and self.p.smiles[j]!=self.p.smiles[i]: neg.append(j)
            if len(neg)>=self.n_neg: break
        return int(i), pos, neg


def collate(b):
    return [x[0] for x in b], [x[1] for x in b], [x[2] for x in b]


@torch.no_grad()
def eval_dev(model, pairs, n_neg=100):
    model.eval(); dev=np.flatnonzero(pairs.rows.is_dev); tr=np.flatnonzero(~pairs.rows.is_dev)
    seq=torch.from_numpy(pairs.cache).cuda(); mol=torch.from_numpy(pairs.rows.x_z).cuda()
    rng=np.random.default_rng(0); y=[]; s=[]
    for i in dev:
        sp=float(model(seq[i:i+1], mol[i:i+1])[0])
        cand=[]
        while len(cand)<n_neg:
            j=int(rng.choice(tr))
            if pairs.group[j]!=pairs.group[i] and pairs.smiles[j]!=pairs.smiles[i]: cand.append(j)
        sn=model(seq[i:i+1].repeat(len(cand),1), mol[torch.tensor(cand).cuda()]).cpu().numpy()
        y += [1]+[0]*len(cand); s += [sp]+sn.tolist()
    return dict(auroc=auroc(y,s), pr_auc=pr_auc(y,s), n_pos=len(dev), n_neg=len(s)-len(dev))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home()/"pamol-modlab/data"))
    ap.add_argument("--out", default=str(Path.home()/"pamol-round912/checkpoints"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-pos", type=int, default=3)
    ap.add_argument("--n-neg", type=int, default=4)
    ap.add_argument("--hard", default="")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args=ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    p=PairData(args.data); hard=np.load(args.hard)[:len(p.train_idx)] if args.hard else None
    ds=MultiDataset(p,p.train_idx,args.max_pos,args.n_neg,hard=hard)
    dl=DataLoader(ds,batch_size=args.batch,shuffle=True,collate_fn=collate,drop_last=True,num_workers=0)
    model=MatchingNet("s1").to(args.device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    print(json.dumps({"n_train":len(p.train_idx),"n_dev":len(p.dev_idx),"batch":args.batch,"max_pos":args.max_pos,"n_neg":args.n_neg}),flush=True)
    t0=time.time(); step=0
    for ep in range(1,args.epochs+1):
        model.train(); ls=[]
        for anchors, poss, negs in dl:
            n=len(anchors)
            p_seq=torch.from_numpy(p.cache[anchors]).to(args.device)
            p_emb=torch.nn.functional.normalize(model.pocket(p_seq),dim=-1)
            m_idx=[]; m_grp=[]; m_txt=[]
            for i,ps,ns in zip(anchors,poss,negs):
                for j in ps+ns:
                    m_idx.append(j); m_grp.append(int(p.group[j])); m_txt.append(p.smiles[j])
            m_emb=torch.nn.functional.normalize(model.mol(torch.from_numpy(p.rows.x_z[m_idx]).to(args.device)),dim=-1)
            logits=p_emb @ m_emb.t() / 0.07
            mask=torch.zeros(n,len(m_idx),device=args.device)
            for i,a in enumerate(anchors):
                for j,g in enumerate(m_grp):
                    if g==int(p.group[a]) and m_txt[j]!=p.smiles[a]: mask[i,j]=1
            # always include own ligand as positive
            for i,a in enumerate(anchors):
                for j in m_idx:
                    if j==a: mask[i,m_idx.index(j)]=1
            logp=torch.log_softmax(logits,dim=-1)
            loss=-(mask*logp).sum()/mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            step+=1; ls.append(float(loss.detach()))
            if args.max_steps and step>=args.max_steps: break
        rec={"epoch":ep,"loss":float(np.mean(ls)),"minutes":round((time.time()-t0)/60,2)}
        print(json.dumps(rec),flush=True)
        if args.max_steps and step>=args.max_steps: break
    m=eval_dev(model,p,100 if not args.smoke else 10)
    torch.save({"kind":"s1","multi":True,"model":model.state_dict(),"metrics":m,"args":vars(args)},Path(args.out)/("matching_s1_hard.pt" if args.hard else "matching_s1_multi.pt"))
    (Path(args.out)/"matching_s1_multi.json").write_text(json.dumps(m,indent=1))
    print(json.dumps(m,indent=1),flush=True)


if __name__=="__main__": main()



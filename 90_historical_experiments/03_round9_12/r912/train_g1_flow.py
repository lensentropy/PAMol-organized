"""Conditional RealNVP on DDC latent, conditioned on E0 Fp; density model alternative to GAN."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from pmlab.data import RowData, RowDataset, collate_rows


class Coupling(nn.Module):
    def __init__(self, d=512, h=256, cond=768, mask=None):
        super().__init__(); self.register_buffer('mask', mask)
        self.net=nn.Sequential(nn.Linear(d+cond,h),nn.GELU(),nn.Linear(h,h),nn.GELU(),nn.Linear(h,2*d))
    def forward(self,x,c,rev=False):
        x1=x*self.mask; x2=x*(1-self.mask)
        s,t=self.net(torch.cat([x1,c],-1)).chunk(2,-1)
        s=0.5*torch.tanh(s); s=s*(1-self.mask); t=t*(1-self.mask)
        if rev: y=x2*torch.exp(-s)+t; return x1+y, -s.sum(-1)
        y=x2*torch.exp(s)+t; return x1+y, s.sum(-1)

class Flow(nn.Module):
    def __init__(self,d=512,cond=768,layers=8):
        super().__init__(); self.layers=nn.ModuleList()
        for i in range(layers):
            mask=torch.zeros(d); mask[i%2::2]=1
            self.layers.append(Coupling(d,256,cond,mask))
    def forward(self,x,c):
        ld=0
        for l in self.layers: x,dl=l(x,c); ld=ld+dl
        return x,ld
    def inverse(self,z,c):
        x=z
        for l in reversed(self.layers): x,_=l(x,c,rev=True)
        return x


class FlowShift(Flow):
    def __init__(self,d=512,cond=768,layers=8):
        super().__init__(d,cond,layers); self.shift=nn.Linear(cond,d)
    def forward(self,x,c):
        z,ld=super().forward(x,c); return z+self.shift(c),ld
    def inverse(self,z,c):
        return super().inverse(z-self.shift(c),c)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='/home/jiangtao/pamol-modlab/data')
    ap.add_argument('--out',default='/home/jiangtao/pamol-round912/checkpoints'); ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--batch',type=int,default=128); ap.add_argument('--lr',type=float,default=1e-3); ap.add_argument('--device',default='cuda')
    ap.add_argument('--cond-source',default='e0')
    a=ap.parse_args(); torch.manual_seed(0); np.random.seed(0)
    rows=RowData(a.data,a.cond_source); tr=np.flatnonzero(~rows.is_dev)
    dl=DataLoader(RowDataset(rows,tr),batch_size=a.batch,shuffle=True,drop_last=True,num_workers=0,collate_fn=collate_rows)
    m=Flow(512,rows.cond.shape[1],8).to(a.device); opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4)
    t0=time.time(); hist=[]
    print(json.dumps({'n':len(tr),'params':sum(p.numel() for p in m.parameters())}),flush=True)
    for ep in range(1,a.epochs+1):
        m.train(); ls=[]
        for b in dl:
            x=b['x'].to(a.device); c=b['cond'].to(a.device)
            z,ld=m(x,c); loss=(0.5*z.pow(2).sum(1)-ld).mean()/512
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.0); opt.step(); ls.append(float(loss.detach()))
        rec={'epoch':ep,'nll_per_dim':float(np.mean(ls)),'minutes':round((time.time()-t0)/60,2)}; hist.append(rec); print(json.dumps(rec),flush=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({'model':m.state_dict(),'name':'flow_cond','cond':'mlp','cond_source':a.cond_source,'args':vars(a),'history':hist},out/'gen_flow_cond.pt')
    (out/'gen_flow_cond.json').write_text(json.dumps({'history':hist,'args':vars(a)},indent=1)); print('DONE',flush=True)

if __name__=='__main__': main()





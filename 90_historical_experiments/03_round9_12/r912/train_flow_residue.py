"""Conditional flow with precomputed residue-token pocket encoder."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from r912.train_g1_flow import FlowShift
from r912.train_s4_residue import A2I
from pmlab.data import RowData

class RC(nn.Module):
    def __init__(self,d=64,cond=128,heads=4,layers=1):
        super().__init__(); self.emb=nn.Embedding(22,d); self.coord=nn.Linear(3,d)
        layer=nn.TransformerEncoderLayer(d,heads,4*d,batch_first=True,norm_first=True,dropout=0.1)
        self.enc=nn.TransformerEncoder(layer,layers); self.out=nn.Linear(d,cond)
    def forward(self,ids,xyz,mask):
        h=self.emb(ids)+self.coord(xyz); h=self.enc(h,src_key_padding_mask=~mask)
        h=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        return self.out(h)

def prep_all(rows):
    seqs=rows.pockets.tr['seq']; coords=rows.pockets.tr['coords']; lens=rows.pockets.tr['lens']; N=len(seqs); L=128
    ids=np.full((N,L),21,np.int64); xyz=np.zeros((N,L,3),np.float32); mask=np.zeros((N,L),bool)
    for i in range(N):
        s=str(seqs[i]); n=min(int(lens[i]),L,len(s)); ids[i,:n]=[A2I.get(c,20) for c in s[:n]]; xyz[i,:n]=coords[i,:n]; mask[i,:n]=True
    return torch.from_numpy(ids),torch.from_numpy(xyz),torch.from_numpy(mask)

class DS(Dataset):
    def __init__(self,rows,idx,ids,xyz,mask): self.rows=rows; self.idx=np.asarray(idx); self.ids=ids; self.xyz=xyz; self.mask=mask
    def __len__(self): return len(self.idx)
    def __getitem__(self,k):
        i=int(self.idx[k]); return torch.from_numpy(self.rows.x_z[i]),self.ids[i],self.xyz[i],self.mask[i]

def coll(b): return (torch.stack([x[0] for x in b]),torch.stack([x[1] for x in b]),torch.stack([x[2] for x in b]),torch.stack([x[3] for x in b]))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='/home/jiangtao/pamol-modlab/data')
    ap.add_argument('--out',default='/home/jiangtao/pamol-round912/checkpoints/flow_res'); ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--batch',type=int,default=128); ap.add_argument('--lr',type=float,default=1e-3); ap.add_argument('--device',default='cuda')
    ap.add_argument('--lam-support',type=float,default=1.0)
    ap.add_argument('--lam-cond',type=float,default=0.0)
    a=ap.parse_args(); torch.manual_seed(0); np.random.seed(0)
    rows=RowData(a.data); ids,xyz,mask=prep_all(rows); dl=DataLoader(DS(rows,np.flatnonzero(~rows.is_dev),ids,xyz,mask),batch_size=a.batch,shuffle=True,drop_last=True,num_workers=0)
    rc=RC().to(a.device); fl=FlowShift(512,128,4).to(a.device); opt=torch.optim.AdamW(list(rc.parameters())+list(fl.parameters()),lr=a.lr,weight_decay=1e-4)
    t0=time.time(); print(json.dumps({'params':sum(p.numel() for p in rc.parameters())+sum(p.numel() for p in fl.parameters())}),flush=True)
    for ep in range(1,a.epochs+1):
        rc.train(); fl.train(); ls=[]
        for x,ii,xx,mm in dl:
            x=x.to(a.device); ii=ii.to(a.device); xx=xx.to(a.device); mm=mm.to(a.device)
            c=rc(ii,xx,mm); z,ld=fl(x,c); loss=(0.5*z.pow(2).sum(1)-ld).mean()/512
            if a.lam_cond>0:
                cw=c[torch.roll(torch.arange(len(c),device=c.device),1)]
                zw,ldw=fl(x,cw); lp=(-0.5*zw.pow(2).sum(1)+ldw)/512
                lpc=(-0.5*z.pow(2).sum(1)+ld)/512
                loss=loss+a.lam_cond*torch.nn.functional.softplus(-(lpc-lp)+1.0).mean()
            z0=torch.randn_like(x); fake=fl.inverse(z0,c); d2=((fake[:,None]-x[None])**2).sum(-1); bw=d2.median().clamp(min=1e-6); k=lambda a,b: torch.exp(-((a[:,None]-b[None])**2).sum(-1)/bw); sup=k(fake,fake).mean()+k(x,x).mean()-2*k(fake,x).mean(); loss=loss+a.lam_support*sup
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(list(rc.parameters())+list(fl.parameters()),5.0); opt.step(); ls.append(float(loss.detach()))
        print(json.dumps({'epoch':ep,'nll_per_dim':float(np.mean(ls)),'minutes':round((time.time()-t0)/60,2)}),flush=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.save({'rc':rc.state_dict(),'flow':fl.state_dict(),'args':vars(a),'cond':'residue'},out/'gen_flow_res.pt'); print('DONE',flush=True)

if __name__=='__main__': main()




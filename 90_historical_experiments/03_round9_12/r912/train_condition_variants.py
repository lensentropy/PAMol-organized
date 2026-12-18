"""Condition ablation: SeqF / StruF / SeqF+StruF / CrossF (MCF), with official G1/D/SD."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from pmlab.data import RowData
from r912.official_pamol import G1, D, SD
from r912.hgnn_exact import HGNN768, MCFLowRank


class Variant(nn.Module):
    def __init__(self, mode):
        super().__init__(); self.mode=mode
        if mode in ('struct','concat','cross'): self.h=HGNN768()
        if mode == 'seq': self.seq=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,512))
        if mode == 'struct': self.sproj=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,512))
        if mode == 'concat': self.seq=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,512)); self.sproj=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,512)); self.fuse=nn.Sequential(nn.Linear(1024,512),nn.LayerNorm(512),nn.GELU(),nn.Linear(512,512))
        if mode == 'cross': self.mcf=MCFLowRank(seq_dim=768)
    def forward(self,b,seq):
        if self.mode=='seq': return self.seq(seq)
        h=self.h(b['x'],b['g'],b['mask'])
        if self.mode=='struct': return self.sproj(h)
        if self.mode=='concat': return self.fuse(torch.cat([self.sproj(h),self.seq(seq)],-1))
        return self.mcf(h,seq)


def gp(d,sd,real,fake,c):
    a=torch.rand(real.size(0),1,device=real.device); x=(a*real+(1-a)*fake).requires_grad_(True)
    out=(d(x)+sd(x,c))/2; g=torch.autograd.grad(out.sum(),x,create_graph=True)[0]
    return ((g.norm(2,dim=1)-1)**2).mean()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=['seq','struct','concat','cross']); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--batch',type=int,default=64); ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--n-critic',type=int,default=5); ap.add_argument('--lambda-gp',type=float,default=10.0); ap.add_argument('--out',required=True); ap.add_argument('--device',default='cuda'); ap.add_argument('--seed',type=int,default=0); a=ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); r=RowData('/home/jiangtao/pamol-modlab/data'); tr=np.flatnonzero(~r.is_dev)
    seq_all=np.asarray(np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_train_768.npy',mmap_mode='r')[r.pockets.graph_index],dtype=np.float32)
    enc=Variant(a.mode).to(a.device); g=G1(cond_dim=512).to(a.device); d=D().to(a.device); sd=SD(cond_dim=512).to(a.device)
    for p in sd.parameters(): p.requires_grad_(False)
    og=torch.optim.Adam(list(enc.parameters())+list(g.parameters()),lr=a.lr,betas=(.5,.999)); od=torch.optim.Adam(d.parameters(),lr=a.lr,betas=(.5,.999))
    t0=time.time(); print(json.dumps({'mode':a.mode,'params_enc':sum(p.numel() for p in enc.parameters())}),flush=True)
    for ep in range(1,a.epochs+1):
        enc.train(); g.train(); d.train(); rng=np.random.default_rng(a.seed+ep); order=rng.permutation(tr); ls=[]
        for k in range(0,len(order)-a.batch+1,a.batch):
            idx=order[k:k+a.batch]; b=r.pockets.graph_batch(idx,a.device); seq=torch.from_numpy(seq_all[idx]).to(a.device); x=torch.from_numpy(r.x_z[idx]).to(a.device)
            with torch.no_grad(): c0=enc(b,seq)
            for _ in range(a.n_critic):
                z=torch.randn(len(idx),512,device=a.device); fake=g(z,c0).detach(); od.zero_grad(set_to_none=True)
                ld=-(d(x)+sd(x,c0)).mean()/2+(d(fake)+sd(fake,c0)).mean()/2+a.lambda_gp*gp(d,sd,x,fake,c0); ld.backward(); od.step()
            enc.zero_grad(set_to_none=True); g.zero_grad(set_to_none=True); c=enc(b,seq); z=torch.randn(len(idx),512,device=a.device); fake=g(z,c)
            lg=-(d(fake)+sd(fake,c)).mean()/2; lg.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters())+list(g.parameters()),5.0); og.step(); ls.append(float(lg.detach()))
        if ep%10==0 or ep==1: print(json.dumps({'epoch':ep,'g_loss':float(np.mean(ls)),'minutes':round((time.time()-t0)/60,2)}),flush=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.save({'mode':a.mode,'enc':enc.state_dict(),'g':g.state_dict(),'epoch':a.epochs},out/'model.pt'); print('DONE',flush=True)

if __name__=='__main__': main()

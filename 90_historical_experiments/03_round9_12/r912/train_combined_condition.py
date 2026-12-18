"""Combine frozen SAGE pocket structure with ProteinBERT sequence (concat/cross) + official G1."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from pmlab.data import RowData
from r912.official_pamol import G1, D, SD
from r912.hgnn_exact import MCFLowRank
from r912.graph_matching import GraphMatchNet


class ConcatFusion(nn.Module):
    def __init__(self):
        super().__init__(); self.sproj=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,512)); self.qproj=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,512)); self.fuse=nn.Sequential(nn.Linear(1024,512),nn.LayerNorm(512),nn.GELU(),nn.Linear(512,512))
    def forward(self,s,q): return self.fuse(torch.cat([self.sproj(s),self.qproj(q)],-1))


def gp(d,sd,real,fake,c):
    a=torch.rand(real.size(0),1,device=real.device); x=(a*real+(1-a)*fake).requires_grad_(True)
    out=(d(x)+sd(x,c))/2; g=torch.autograd.grad(out.sum(),x,create_graph=True)[0]
    return ((g.norm(2,dim=1)-1)**2).mean()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['concat','cross'],required=True); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--batch',type=int,default=64); ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--n-critic',type=int,default=5); ap.add_argument('--lambda-gp',type=float,default=10.0); ap.add_argument('--out',required=True); ap.add_argument('--device',default='cuda'); ap.add_argument('--seed',type=int,default=0); a=ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); r=RowData('/home/jiangtao/pamol-modlab/data'); tr=np.flatnonzero(~r.is_dev)
    seq_all=np.asarray(np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_train_768.npy',mmap_mode='r')[r.pockets.graph_index],dtype=np.float32)
    base=GraphMatchNet('sage','nce').to(a.device); ck=torch.load('/home/jiangtao/pamol-round912/checkpoints/encoder_sage_nce.pt',map_location='cpu',weights_only=False); base.load_state_dict(ck['model']); base.eval()
    for p in base.parameters(): p.requires_grad_(False)
    fuse=ConcatFusion().to(a.device) if a.mode=='concat' else MCFLowRank(seq_dim=768).to(a.device)
    g=G1(cond_dim=512).to(a.device); d=D().to(a.device); sd=SD(cond_dim=512).to(a.device)
    for p in sd.parameters(): p.requires_grad_(False)
    og=torch.optim.Adam(list(fuse.parameters())+list(g.parameters()),lr=a.lr,betas=(.5,.999)); ema_g={k:v.detach().clone() for k,v in g.state_dict().items()}; od=torch.optim.Adam(d.parameters(),lr=a.lr,betas=(.5,.999))
    t0=time.time(); print(json.dumps({'mode':a.mode,'fuse_params':sum(p.numel() for p in fuse.parameters())}),flush=True)
    for ep in range(1,a.epochs+1):
        fuse.train(); g.train(); d.train(); rng=np.random.default_rng(a.seed+ep); order=rng.permutation(tr); ls=[]
        for k in range(0,len(order)-a.batch+1,a.batch):
            idx=order[k:k+a.batch]; b=r.pockets.graph_batch(idx,a.device); seq=torch.from_numpy(seq_all[idx]).to(a.device); x=torch.from_numpy(r.x_z[idx]).to(a.device)
            with torch.no_grad(): s=base.pocket(b['x'],b['g'],b['mask'],b['coords'])
            for _ in range(a.n_critic):
                c0=fuse(s,seq).detach()
                z=torch.randn(len(idx),512,device=a.device); fake=g(z,c0).detach(); od.zero_grad(set_to_none=True)
                ld=-(d(x)+sd(x,c0)).mean()/2+(d(fake)+sd(fake,c0)).mean()/2+a.lambda_gp*gp(d,sd,x,fake,c0); ld.backward(); od.step()
            og.zero_grad(set_to_none=True); c=fuse(s,seq); z=torch.randn(len(idx),512,device=a.device); fake=g(z,c)
            lg=-(d(fake)+sd(fake,c)).mean()/2; lg.backward(); torch.nn.utils.clip_grad_norm_(list(fuse.parameters())+list(g.parameters()),5.0); og.step()
            with torch.no_grad():
                for kk,vv in g.state_dict().items():
                    if ema_g[kk].dtype.is_floating_point: ema_g[kk].mul_(0.999).add_(vv.detach(),alpha=0.001)
            ls.append(float(lg.detach()))
        if ep%10==0 or ep==1: print(json.dumps({'epoch':ep,'g_loss':float(np.mean(ls)),'minutes':round((time.time()-t0)/60,2)}),flush=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.save({'mode':a.mode,'fuse':fuse.state_dict(),'g':g.state_dict(),'g_ema':ema_g,'epoch':a.epochs},out/'model.pt'); print('DONE',flush=True)

if __name__=='__main__': main()




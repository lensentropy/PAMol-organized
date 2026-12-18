import argparse, json, time
from pathlib import Path
import numpy as np, torch
from pmlab.data import RowData
from r912.official_pamol import G1, D, SD
from r912.hgnn_exact import HGNN768, MCFLowRank

def gp(d, sd, real, fake, c):
    a=torch.rand(real.size(0),1,device=real.device); x=(a*real+(1-a)*fake).requires_grad_(True)
    out=(d(x)+sd(x,c))/2; g=torch.autograd.grad(out.sum(),x,create_graph=True)[0]
    return ((g.norm(2,dim=1)-1)**2).mean()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=400); ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--d-lr',type=float,default=1e-4); ap.add_argument('--n-critic',type=int,default=5); ap.add_argument('--lambda-gp',type=float,default=10.0)
    ap.add_argument('--out',default='/home/jiangtao/pamol-round912/checkpoints/official_hgnn'); ap.add_argument('--device',default='cuda'); ap.add_argument('--seed',type=int,default=0)
    a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    r=RowData('/home/jiangtao/pamol-modlab/data'); tr=np.flatnonzero(~r.is_dev)
    seq_all=np.load('/home/jiangtao/bwm-pamol/data/features/proteinbert_train_768.npy',mmap_mode='r'); seq_all=np.asarray(seq_all[r.pockets.graph_index],dtype=np.float32)
    h=HGNN768().to(a.device); mcf=MCFLowRank().to(a.device); g=G1(cond_dim=512).to(a.device); d=D().to(a.device); sd=SD(cond_dim=512).to(a.device)
    for p in sd.parameters(): p.requires_grad_(False)
    og=torch.optim.Adam(list(h.parameters())+list(mcf.parameters())+list(g.parameters()),lr=a.lr,betas=(.5,.999))
    ema_g={k:v.detach().clone() for k,v in g.state_dict().items()}
    od=torch.optim.Adam(d.parameters(),lr=a.d_lr,betas=(.5,.999))
    t0=time.time(); print(json.dumps({'n':len(tr),'params_h':sum(p.numel() for p in h.parameters()),'params_mcf':sum(p.numel() for p in mcf.parameters())}),flush=True)
    for ep in range(1,a.epochs+1):
        h.train(); mcf.train(); g.train(); d.train(); rng=np.random.default_rng(a.seed+ep); order=rng.permutation(tr); ls=[]
        for k in range(0,len(order)-a.batch+1,a.batch):
            idx=order[k:k+a.batch]; b=r.pockets.graph_batch(idx,a.device); seq=torch.from_numpy(seq_all[idx]).to(a.device); x=torch.from_numpy(r.x_z[idx]).to(a.device)
            with torch.no_grad():
                ht=h(b['x'],b['g'],b['mask']); c0=mcf(ht,seq)
            for _ in range(a.n_critic):
                z=torch.randn(len(idx),512,device=a.device); fake=g(z,c0).detach(); od.zero_grad(set_to_none=True)
                ld=-(d(x)+sd(x,c0)).mean()/2+(d(fake)+sd(fake,c0)).mean()/2+a.lambda_gp*gp(d,sd,x,fake,c0)
                ld.backward(); od.step()
            ht=h(b['x'],b['g'],b['mask']); c=mcf(ht,seq); z=torch.randn(len(idx),512,device=a.device); fake=g(z,c)
            og.zero_grad(set_to_none=True); lg=-(d(fake)+sd(fake,c)).mean()/2; lg.backward(); torch.nn.utils.clip_grad_norm_(list(h.parameters())+list(mcf.parameters())+list(g.parameters()),5.0); og.step()
            with torch.no_grad():
                for kk,vv in g.state_dict().items():
                    if ema_g[kk].dtype.is_floating_point: ema_g[kk].mul_(0.999).add_(vv.detach(),alpha=0.001)
            ls.append(float(lg.detach()))
        rec={'epoch':ep,'g_loss':float(np.mean(ls)),'minutes':round((time.time()-t0)/60,2)}; 
        if ep%10==0 or ep==1: print(json.dumps(rec),flush=True)
        if ep%20==0:
            out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.save({'h':h.state_dict(),'mcf':mcf.state_dict(),'g':g.state_dict(),'g_ema':ema_g,'epoch':ep},out/'model.pt')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.save({'h':h.state_dict(),'mcf':mcf.state_dict(),'g':g.state_dict(),'g_ema':ema_g,'epoch':a.epochs},out/'model.pt'); print('DONE',flush=True)

if __name__=='__main__': main()





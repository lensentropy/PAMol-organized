import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from pmlab.data import RowData
from r912.official_pamol import G1, D, SD

def gp(d, sd, real, fake, c):
    a=torch.rand(real.size(0),1,device=real.device); x=(a*real+(1-a)*fake).requires_grad_(True)
    out=(d(x)+sd(x,c))/2
    g=torch.autograd.grad(out.sum(),x,create_graph=True)[0]
    return ((g.norm(2,dim=1)-1)**2).mean()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=2000); ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--lr',type=float,default=1e-4); ap.add_argument('--n-critic',type=int,default=5); ap.add_argument('--lambda-gp',type=float,default=10.0)
    ap.add_argument('--max-steps',type=int,default=0); ap.add_argument('--out',default='/home/jiangtao/pamol-round912/checkpoints/official_g1')
    ap.add_argument('--device',default='cuda'); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--freeze-sd',action='store_true'); a=ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); r=RowData('/home/jiangtao/pamol-modlab/data','e0'); tr=np.flatnonzero(~r.is_dev)
    g=G1().to(a.device); d=D().to(a.device); sd=SD().to(a.device)
    og=torch.optim.Adam(g.parameters(),lr=a.lr,betas=(.5,.999)); od=torch.optim.Adam(list(d.parameters())+( [] if a.freeze_sd else list(sd.parameters())),lr=a.lr,betas=(.5,.999))
    if a.freeze_sd:
        for p in sd.parameters(): p.requires_grad_(False)
    t0=time.time(); hist=[]; print(json.dumps({'n':len(tr),'params_g':sum(p.numel() for p in g.parameters()),'params_d':sum(p.numel() for p in d.parameters())+sum(p.numel() for p in sd.parameters())}),flush=True)
    for ep in range(1,a.epochs+1):
        g.train(); d.train(); sd.train(); rng=np.random.default_rng(a.seed+ep); order=rng.permutation(tr); ls=[]
        for k in range(0,len(order)-a.batch+1,a.batch):
            idx=order[k:k+a.batch]; x=torch.from_numpy(r.x_z[idx]).to(a.device); c=torch.from_numpy(r.cond[idx]).to(a.device)
            z=torch.randn(len(idx),512,device=a.device); fake=g(z,c)
            od.zero_grad(set_to_none=True)
            ld=-(d(x)+sd(x,c)).mean()/2+(d(fake.detach())+sd(fake.detach(),c)).mean()/2+a.lambda_gp*gp(d,sd,x,fake.detach(),c)
            ld.backward(); od.step()
            if (k//a.batch)%a.n_critic==0:
                og.zero_grad(set_to_none=True); z=torch.randn(len(idx),512,device=a.device); fake=g(z,c)
                lg=-(d(fake)+sd(fake,c)).mean()/2; lg.backward(); torch.nn.utils.clip_grad_norm_(g.parameters(),5.0); og.step(); ls.append(float(lg.detach()))
            if a.max_steps and (k//a.batch)>=a.max_steps: break
        rec={'epoch':ep,'g_loss':float(np.mean(ls)) if ls else None,'minutes':round((time.time()-t0)/60,2)}; hist.append(rec)
        if ep%10==0 or ep==1: print(json.dumps(rec),flush=True)
        if ep%100==0:
            out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.save({'model':g.state_dict(),'name':'g1','cond':'mlp','cond_source':'e0','cond_input_dim':768,'epoch':ep},out/'gen_g1_mlp.pt')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.save({'model':g.state_dict(),'name':'g1','cond':'mlp','cond_source':'e0','cond_input_dim':768,'epoch':a.epochs,'history':hist},out/'gen_g1_mlp.pt'); print('DONE',flush=True)

if __name__=='__main__': main()


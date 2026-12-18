"""G1 conditioned on E0 Fp, trained on SELFIES-AE 512 latent instead of DDC latent."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from pmlab.data import RowData, RowDataset, collate_rows
from pmlab.models import make_generator, Critic, SupervisedCritic
from pmlab.train_generator import gradient_penalty, EMA


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='/home/jiangtao/pamol-modlab/data')
    ap.add_argument('--lat',default='/home/jiangtao/pamol-round912/data/selfies_train_latent.npy')
    ap.add_argument('--out',default='/home/jiangtao/pamol-round912/checkpoints')
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    rows=RowData(args.data); lat=np.load(args.lat).astype(np.float32)
    mu=lat.mean(0); sd=lat.std(0)+1e-6
    rows.x=lat; rows.x_mean=mu; rows.x_std=sd; rows.x_z=(lat-mu)/sd
    tr=np.flatnonzero(~rows.is_dev)
    dl=DataLoader(RowDataset(rows,tr),batch_size=args.batch,shuffle=True,drop_last=True,num_workers=0,collate_fn=collate_rows)
    gen=make_generator('g1','mlp').to(args.device)
    d=Critic(512).to(args.device); sdnet=SupervisedCritic(gen.cond.out_dim).to(args.device)
    optg=torch.optim.Adam(gen.parameters(),lr=args.lr,betas=(0.5,0.999))
    optd=torch.optim.Adam(d.parameters(),lr=args.lr,betas=(0.5,0.999))
    opts=torch.optim.Adam(sdnet.parameters(),lr=args.lr,betas=(0.5,0.999))
    ema=EMA(gen,0.999); hist=[]; t0=time.time()
    print(json.dumps({'n_train':len(tr),'latent_mean':float(mu.mean()),'latent_std':float(sd.mean())}),flush=True)
    for ep in range(1,args.epochs+1):
        gen.train(); d.train(); sdnet.train(); ls=[]
        for b in dl:
            x=b['x'].to(args.device); c=b['cond'].to(args.device); z=torch.randn(x.size(0),512,device=args.device)
            fake=gen(z,c).detach(); cc=gen.cond(c); cw=gen.cond(torch.roll(c,1))
            gp=gradient_penalty(d,sdnet,x,fake,cc,args.device)
            loss_d=(d(fake)+sdnet(fake,cc)).mean()/2-(d(x)+sdnet(x,cc)).mean()/2+10*gp
            optd.zero_grad(set_to_none=True); opts.zero_grad(set_to_none=True); loss_d.backward()
            torch.nn.utils.clip_grad_norm_(list(d.parameters())+list(sdnet.parameters()),5.0); optd.step(); opts.step()
            fake=gen(z,c); cc=gen.cond(c); cw=gen.cond(torch.roll(c,1))
            loss_g=-(d(fake)+sdnet(fake,cc)).mean()/2
            optg.zero_grad(set_to_none=True); loss_g.backward(); torch.nn.utils.clip_grad_norm_(gen.parameters(),1.0); optg.step(); ema.update(gen)
            ls.append([float(loss_d.detach()),float(loss_g.detach())])
        rec={'epoch':ep,'loss':np.mean(ls,0).tolist(),'minutes':round((time.time()-t0)/60,2)}
        hist.append(rec); print(json.dumps(rec),flush=True)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    ck={'model':gen.state_dict(),'ema':ema.shadow,'critic':d.state_dict(),'sd':sdnet.state_dict(),
        'name':'g1','cond':'mlp','cond_source':'e0','latent_space':'selfies','args':vars(args),'history':hist,'latent_mean':mu,'latent_std':sd}
    torch.save(ck,out/'gen_g1_selfies.pt'); (out/'gen_g1_selfies.json').write_text(json.dumps({'history':hist,'args':vars(args)},indent=1))
    print('DONE',flush=True)

if __name__=='__main__': main()

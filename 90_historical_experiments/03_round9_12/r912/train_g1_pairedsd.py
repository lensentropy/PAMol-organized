"""G1 with independent paired SD: D=WGAN-GP, SD=BCE correct/wrong, no shared GP."""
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
    ap.add_argument("--data", default=str(Path.home()/"pamol-modlab/data"))
    ap.add_argument("--g1", default=str(Path.home()/"pamol-modlab/checkpoints/gen_g1_mlp.pt"))
    ap.add_argument("--out", default=str(Path.home()/"pamol-round912/checkpoints"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--tag", default="g1_pairedsd")
    ap.add_argument("--lam-div", type=float, default=0.0)
    ap.add_argument("--lam-bank", type=float, default=0.0)
    ap.add_argument("--device", default="cuda")
    args=ap.parse_args()
    dev=args.device; torch.manual_seed(0); np.random.seed(0)
    rows=RowData(args.data); tr=np.flatnonzero(~rows.is_dev)
    dl=DataLoader(RowDataset(rows,tr),batch_size=args.batch,shuffle=True,drop_last=True,num_workers=0,collate_fn=collate_rows)
    gen=make_generator("g1","mlp").to(dev); ck=torch.load(args.g1,map_location="cpu",weights_only=False)
    gen.load_state_dict(ck.get("ema",ck["model"]))
    d=Critic(512).to(dev); sd=SupervisedCritic(gen.cond.out_dim).to(dev)
    if ck.get("critic"): d.load_state_dict(ck["critic"])
    if ck.get("sd"): sd.load_state_dict(ck["sd"])
    optg=torch.optim.Adam(gen.parameters(),lr=args.lr,betas=(0.5,0.999))
    optd=torch.optim.Adam(d.parameters(),lr=args.lr,betas=(0.5,0.999))
    opts=torch.optim.Adam(sd.parameters(),lr=args.lr,betas=(0.5,0.999))
    ema=EMA(gen,0.999); hist=[]; step=0; t0=time.time()
    bce=torch.nn.functional.binary_cross_entropy_with_logits
    bank=None
    for ep in range(1,args.epochs+1):
        gen.train(); d.train(); sd.train(); ls=[]
        for b in dl:
            x=b["x"].to(dev); c=b["cond"].to(dev)
            z=torch.randn(x.size(0),512,device=dev); fake=gen(z,c)
            cc=gen.cond(c); wrong=torch.roll(c,1); cw=gen.cond(wrong)
            # D WGAN-GP only
            gp=gradient_penalty(d, lambda xx, _c: torch.zeros_like(xx[:, :1]), x, fake.detach(), cc, dev) if False else None
            # independent D GP
            a=torch.rand(x.size(0),1,device=dev); interp=(a*x+(1-a)*fake.detach()).requires_grad_(True)
            g=torch.autograd.grad(d(interp),interp,torch.ones_like(d(interp)),create_graph=True)[0]
            loss_d=d(fake.detach()).mean()-d(x).mean()+10*((g.norm(2,dim=1)-1)**2).mean()
            optd.zero_grad(set_to_none=True); loss_d.backward(); torch.nn.utils.clip_grad_norm_(d.parameters(),5.0); optd.step()
            # SD paired BCE
            sp=sd(x,cc); sn=sd(x,cw); sf=sd(fake.detach(),cc)
            loss_sd=bce(sp,torch.ones_like(sp))+bce(sn,torch.zeros_like(sn))+bce(sf,torch.zeros_like(sf))
            opts.zero_grad(set_to_none=True); loss_sd.backward(); torch.nn.utils.clip_grad_norm_(sd.parameters(),5.0); opts.step()
            # G: D + paired SD margin
            fake=gen(z,c); cc=gen.cond(c); cw=gen.cond(torch.roll(c,1))
            loss_g=-d(fake).mean()+args.lam*(sd(fake,cc)-sd(fake,cw)).mean()
            if args.lam_div > 0:
                fn=torch.nn.functional.normalize(fake,dim=-1)
                sim=fn @ fn.t()
                off=sim - torch.diag(torch.diagonal(sim))
                loss_g=loss_g+args.lam_div*(off**2).mean()
            if args.lam_bank > 0:
                fn=torch.nn.functional.normalize(fake,dim=-1)
                if bank is not None:
                    bs=fn @ bank.t()
                    loss_g=loss_g+args.lam_bank*torch.relu(bs.max(1).values-0.5).pow(2).mean()
                bank=fn.detach() if bank is None else torch.cat([bank,fn.detach()],0)[-2048:]
            optg.zero_grad(set_to_none=True); loss_g.backward(); torch.nn.utils.clip_grad_norm_(gen.parameters(),1.0); optg.step(); ema.update(gen)
            step+=1; ls.append([float(loss_d.detach()),float(loss_sd.detach()),float(loss_g.detach())])
        rec={"epoch":ep,"loss":np.mean(ls,0).tolist(),"minutes":round((time.time()-t0)/60,2)}
        hist.append(rec); print(json.dumps(rec),flush=True)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":gen.state_dict(),"ema":ema.shadow,"critic":d.state_dict(),"sd":sd.state_dict(),
                "name":"g1","cond":"mlp","cond_source":"e0","args":vars(args),"history":hist},out/f"gen_{args.tag}.pt")
    (out/f"gen_{args.tag}.json").write_text(json.dumps({"history":hist,"args":vars(args)},indent=1))
    print("DONE",out/f"gen_{args.tag}.pt",flush=True)

if __name__=="__main__": main()




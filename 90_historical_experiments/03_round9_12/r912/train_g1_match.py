"""G1 + frozen S1 multi-positive matcher: real conditional GAN fine-tune."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from pmlab.data import RowData, RowDataset, collate_rows
from pmlab.models import make_generator, Critic, SupervisedCritic
from pmlab.train_generator import gradient_penalty, EMA, z_dim_for
from r912.matching_models import MatchingNet


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home()/"pamol-modlab/data"))
    ap.add_argument("--g1", default=str(Path.home()/"pamol-modlab/checkpoints/gen_g1_mlp.pt"))
    ap.add_argument("--matcher", default=str(Path.home()/"pamol-round912/checkpoints/matching_s1_multi.pt"))
    ap.add_argument("--out", default=str(Path.home()/"pamol-round912/checkpoints"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="g1_match")
    args=ap.parse_args()
    dev=args.device; torch.manual_seed(0); np.random.seed(0)
    rows=RowData(args.data); tr=np.flatnonzero(~rows.is_dev)
    dl=DataLoader(RowDataset(rows,tr),batch_size=args.batch,shuffle=True,drop_last=True,num_workers=0,collate_fn=collate_rows)
    gen=make_generator("g1","mlp").to(dev)
    ck=torch.load(args.g1,map_location="cpu",weights_only=False); gen.load_state_dict(ck.get("ema",ck["model"]))
    d=Critic(512).to(dev); sd=SupervisedCritic(gen.cond.out_dim).to(dev)
    if ck.get("critic"): d.load_state_dict(ck["critic"])
    if ck.get("sd"): sd.load_state_dict(ck["sd"])
    mat=MatchingNet("s1").to(dev); mc=torch.load(args.matcher,map_location="cpu",weights_only=False)
    mat.load_state_dict(mc["model"]); mat.eval()
    for p in mat.parameters(): p.requires_grad_(False)
    optg=torch.optim.Adam(gen.parameters(),lr=args.lr,betas=(0.5,0.999))
    optd=torch.optim.Adam(d.parameters(),lr=args.lr,betas=(0.5,0.999))
    opts=torch.optim.Adam(sd.parameters(),lr=args.lr,betas=(0.5,0.999))
    ema=EMA(gen,0.999); seq_cache=rows.pockets.caches["esm2_640"][0]; step=0; hist=[]
    print(json.dumps({"n_train":len(tr),"batch":args.batch,"lam":args.lam,"epochs":args.epochs}),flush=True)
    for ep in range(1,args.epochs+1):
        gen.train(); d.train(); sd.train(); ls=[]; t0=time.time()
        for b in dl:
            x=b["x"].to(dev); c=b["cond"].to(dev); ridx=b["row"].cpu().numpy()
            z=torch.randn(x.size(0),512,device=dev)
            fake=gen(z,c).detach(); cc=gen.cond(c)
            rs=(d(x)+sd(x,cc))/2; fs=(d(fake)+sd(fake,cc))/2
            gp=gradient_penalty(d,sd,x,fake,cc,dev)
            loss_d=fs.mean()-rs.mean()+10*gp
            optd.zero_grad(set_to_none=True); opts.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(list(d.parameters())+list(sd.parameters()),5.0)
            optd.step(); opts.step()
            if step%5==0:
                fake=gen(z,c)
                seq=torch.from_numpy(seq_cache[ridx]).to(dev)
                logits=mat(seq,fake)
                neg=torch.roll(torch.arange(len(ridx)),1)
                neg_logits=mat(seq[neg],fake)
                lc=torch.nn.functional.cross_entropy(torch.stack([logits,neg_logits],1),torch.zeros(len(ridx),dtype=torch.long,device=dev))
                loss_g=-(d(fake)+sd(fake,gen.cond(c))).mean()/2 + args.lam*lc
                optg.zero_grad(set_to_none=True); loss_g.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(),1.0); optg.step(); ema.update(gen)
                ls.append([float(loss_d.detach()),float(loss_g.detach()),float(lc.detach())])
            step+=1
            if args.max_steps and step>=args.max_steps: break
        rec={"epoch":ep,"loss":np.mean(ls,0).tolist(),"minutes":round((time.time()-t0)/60,2)}
        hist.append(rec); print(json.dumps(rec),flush=True)
        if args.max_steps and step>=args.max_steps: break
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":gen.state_dict(),"ema":ema.shadow,"critic":d.state_dict(),"sd":sd.state_dict(),
                "name":"g1","cond":"mlp","cond_source":"e0","matcher":args.matcher,"args":vars(args),"history":hist},
               out/f"gen_{args.tag}.pt")
    (out/f"gen_{args.tag}.json").write_text(json.dumps({"history":hist,"args":vars(args)},indent=1))
    print("DONE",out/f"gen_{args.tag}.pt",flush=True)

if __name__=="__main__": main()

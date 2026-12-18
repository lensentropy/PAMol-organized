"""Condition-specific regression: correct condition reconstructs real DDC latent, wrong condition does not."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from pmlab.data import RowData, RowDataset, collate_rows
from pmlab.models import make_generator, Critic


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home()/"pamol-modlab/data"))
    ap.add_argument("--g1", default=str(Path.home()/"pamol-modlab/checkpoints/gen_g1_mlp.pt"))
    ap.add_argument("--out", default=str(Path.home()/"pamol-round912/checkpoints"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lam-sep", type=float, default=0.1)
    ap.add_argument("--lam-d", type=float, default=0.01)
    ap.add_argument("--tag", default="g1_condreg")
    ap.add_argument("--device", default="cuda")
    args=ap.parse_args()
    dev=args.device; torch.manual_seed(0); np.random.seed(0)
    rows=RowData(args.data); tr=np.flatnonzero(~rows.is_dev)
    dl=DataLoader(RowDataset(rows,tr),batch_size=args.batch,shuffle=True,drop_last=True,num_workers=0,collate_fn=collate_rows)
    gen=make_generator("g1","mlp").to(dev); ck=torch.load(args.g1,map_location="cpu",weights_only=False)
    gen.load_state_dict(ck.get("ema",ck["model"]))
    d=Critic(512).to(dev); d.load_state_dict(ck["critic"]); d.eval()
    for p in d.parameters(): p.requires_grad_(False)
    opt=torch.optim.AdamW(gen.parameters(),lr=args.lr,weight_decay=1e-4)
    hist=[]; t0=time.time()
    for ep in range(1,args.epochs+1):
        gen.train(); ls=[]
        for b in dl:
            x=b["x"].to(dev); c=b["cond"].to(dev); n=x.size(0)
            z=torch.randn(n,512,device=dev)
            f=gen(z,c); fw=gen(z,torch.roll(c,1))
            reg=((f-x)**2).sum(1).mean()
            sep=torch.relu(1.0-((fw-x)**2).sum(1).mean())
            loss=reg+args.lam_sep*sep-args.lam_d*d(f).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(),1.0); opt.step()
            ls.append([float(reg.detach()),float(sep.detach()),float(loss.detach())])
        rec={"epoch":ep,"loss":np.mean(ls,0).tolist(),"minutes":round((time.time()-t0)/60,2)}
        hist.append(rec); print(json.dumps(rec),flush=True)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":gen.state_dict(),"name":"g1","cond":"mlp","cond_source":"e0","args":vars(args),"history":hist},out/f"gen_{args.tag}.pt")
    (out/f"gen_{args.tag}.json").write_text(json.dumps({"history":hist,"args":vars(args)},indent=1))
    print("DONE",out/f"gen_{args.tag}.pt",flush=True)

if __name__=="__main__": main()

"""Frozen G1 backbone + train only condition projector with frozen S1 matcher."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from pmlab.data import RowData, RowDataset, collate_rows
from pmlab.models import make_generator
from r912.matching_models import MatchingNet


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home()/"pamol-modlab/data"))
    ap.add_argument("--g1", default=str(Path.home()/"pamol-modlab/checkpoints/gen_g1_mlp.pt"))
    ap.add_argument("--matcher", default=str(Path.home()/"pamol-round912/checkpoints/matching_s1_multi.pt"))
    ap.add_argument("--out", default=str(Path.home()/"pamol-round912/checkpoints"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--tag", default="g1_condmatcher")
    ap.add_argument("--lam-support", type=float, default=0.0)
    ap.add_argument("--support-mode", default="mmd", choices=["mmd","nn"])
    ap.add_argument("--device", default="cuda")
    args=ap.parse_args()
    dev=args.device; torch.manual_seed(0); np.random.seed(0)
    rows=RowData(args.data); tr=np.flatnonzero(~rows.is_dev)
    dl=DataLoader(RowDataset(rows,tr),batch_size=args.batch,shuffle=True,drop_last=True,num_workers=0,collate_fn=collate_rows)
    gen=make_generator("g1","mlp").to(dev); ck=torch.load(args.g1,map_location="cpu",weights_only=False)
    gen.load_state_dict(ck.get("ema",ck["model"]))
    for p in gen.parameters(): p.requires_grad_(False)
    for p in gen.cond.parameters(): p.requires_grad_(True)
    mat=MatchingNet("s1").to(dev); mc=torch.load(args.matcher,map_location="cpu",weights_only=False)
    mat.load_state_dict(mc["model"]); mat.eval()
    for p in mat.parameters(): p.requires_grad_(False)
    opt=torch.optim.AdamW(gen.cond.parameters(),lr=args.lr,weight_decay=1e-4)
    seq_cache=rows.pockets.caches["esm2_640"][0]; hist=[]; step=0; t0=time.time()
    for ep in range(1,args.epochs+1):
        gen.train(); mat.eval(); ls=[]
        for b in dl:
            c=b["cond"].to(dev); ridx=b["row"].cpu().numpy(); z=torch.randn(len(c),512,device=dev)
            fake=gen(z,c); seq=torch.from_numpy(seq_cache[ridx]).to(dev)
            s=mat(seq,fake); neg=torch.roll(torch.arange(len(ridx)),1)
            sn=mat(seq[neg],fake)
            loss=torch.nn.functional.cross_entropy(torch.stack([s,sn],1),torch.zeros(len(ridx),dtype=torch.long,device=dev))
            if args.lam_support > 0:
                x=b["x"].to(dev)
                d2=((fake[:,None]-x[None])**2).sum(-1)
                if args.support_mode == "mmd":
                    bw=d2.median().clamp(min=1e-6)
                    k=lambda a,b: torch.exp(-((a[:,None]-b[None])**2).sum(-1)/bw)
                    sup=k(fake,fake).mean()+k(x,x).mean()-2*k(fake,x).mean()
                else:
                    sup=d2.min(1).values.mean()
                loss=loss+args.lam_support*sup
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(gen.cond.parameters(),1.0); opt.step()
            ls.append(float(loss.detach())); step+=1
        rec={"epoch":ep,"cond_loss":float(np.mean(ls)),"minutes":round((time.time()-t0)/60,2)}
        hist.append(rec); print(json.dumps(rec),flush=True)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":gen.state_dict(),"name":"g1","cond":"mlp","cond_source":"e0","args":vars(args),"history":hist},
               out/f"gen_{args.tag}.pt")
    (out/f"gen_{args.tag}.json").write_text(json.dumps({"history":hist,"args":vars(args)},indent=1))
    print("DONE",out/f"gen_{args.tag}.pt",flush=True)

if __name__=="__main__": main()



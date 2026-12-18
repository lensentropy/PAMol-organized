from __future__ import annotations
import argparse, copy, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import GeneratorData, LatentConditionDataset, collate_rows
from .models import make_generator

ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/"01_paper_faithful_baseline"))
from pamol_baseline.models import UnsupervisedDiscriminator, SupervisedDiscriminator, combined_score, gradient_penalty


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def mmd2(x,y):
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    if len(x)>512: x=x[np.random.default_rng(0).choice(len(x),512,False)]
    if len(y)>512: y=y[np.random.default_rng(1).choice(len(y),512,False)]
    d=((x[:,None]-x[None])**2).sum(-1)
    bw=max(float(np.median(d[np.triu_indices(len(x),1)])) if len(x)>1 else 1.,1e-6)
    k=lambda a,b: np.exp(-((a[:,None]-b[None])**2).sum(-1)/bw)
    return float(k(x,x).mean()+k(y,y).mean()-2*k(x,y).mean())


def zdim(model): return int(getattr(model,"z_dim",512))

@torch.no_grad()
def sample_model(model,z,c,steps=None):
    if hasattr(model,"sample"):
        if steps is not None:
            try: return model.sample(z,c,steps=steps)
            except TypeError: pass
        return model.sample(z,c)
    return model(z,c)

@torch.no_grad()
def validate(model,rows,device,max_groups=100,n_per=4,steps=None,seed=1234):
    model.eval(); idx=rows.representatives("dev",max_groups)
    if not len(idx): raise RuntimeError("No dev groups")
    generated=[]; real=[]
    for s in range(0,len(idx),16):
        ii=idx[s:s+16]; c=torch.from_numpy(rows.cond[ii]).to(device).repeat_interleave(n_per,0)
        z=torch.randn(len(c),zdim(model),device=device,
                      generator=torch.Generator(device=device).manual_seed(seed+int(ii[0])))
        out=sample_model(model,z,c,steps=steps)
        generated.append(out.cpu().numpy()); real.append(rows.x[ii])
    return {"latent_mmd2":mmd2(np.concatenate(generated),np.concatenate(real)),
            "n_dev_groups":len(idx),"n_generated":len(idx)*n_per}


def main():
    ap=argparse.ArgumentParser(description="Train G1-G6 against fixed E0 conditions; B0 remains in the baseline package.")
    ap.add_argument("--name",required=True,choices=["g1","g2","g3","g4","g5","g6"])
    ap.add_argument("--cond-kind",default="concat",choices=["concat","linear","mlp"],
                    help="concat is the controlled default: all models receive the same raw 512-d E0 condition.")
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--conditions",type=Path,required=True)
    ap.add_argument("--baseline-checkpoint",type=Path,required=True,help="B0/E0 checkpoint used to export conditions and initialize D/SD.")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--epochs",type=int,default=2000)
    ap.add_argument("--batch",type=int,default=64)
    ap.add_argument("--lr",type=float,default=1e-4)
    ap.add_argument("--n-critic",type=int,default=5)
    ap.add_argument("--lambda-gp",type=float,default=10.)
    ap.add_argument("--beta",type=float,default=0.1,help="CVAE KL coefficient for G4")
    ap.add_argument("--diffusion-steps",type=int,default=500)
    ap.add_argument("--flow-sample-steps",type=int,default=50)
    ap.add_argument("--val-every",type=int,default=5)
    ap.add_argument("--val-groups",type=int,default=100)
    ap.add_argument("--val-samples-per-group",type=int,default=4)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-steps",type=int,default=0)
    args=ap.parse_args()
    if args.batch<2 or args.epochs<1: ap.error("batch>=2 and epochs>=1 required")
    seed_all(args.seed); args.out.mkdir(parents=True,exist_ok=True)
    stem=f"{args.name.upper()}_{args.cond_kind}"
    for fn in (f"{stem}.pt",f"{stem}_last.pt",f"{stem}_history.jsonl",f"{stem}_config.json"):
        if (args.out/fn).exists(): raise FileExistsError(args.out/fn)
    rows=GeneratorData(args.data,args.conditions); device=args.device
    base_ck=torch.load(args.baseline_checkpoint,map_location="cpu",weights_only=False)
    if base_ck.get("format")!="pamol-paper-method-baseline-v3":raise ValueError("--baseline-checkpoint must be a 01 B0/E0 checkpoint")
    if base_ck.get("config",{}).get("molecule_representation")!="ddc":
        raise ValueError("G1-G6 package currently uses DDC latent/decoder; use a DDC B0/E0 checkpoint")
    if base_ck.get("config",{}).get("coordinate_subset") != "coord_ok_true":
        raise ValueError("B0/E0 checkpoint must use the shared coord_ok=True subset")
    cond_meta_path=args.conditions/"conditions_e0.json"
    if not cond_meta_path.is_file():raise FileNotFoundError(cond_meta_path)
    cond_meta=json.loads(cond_meta_path.read_text())
    if cond_meta.get("molecule_representation")!="ddc":
        raise ValueError("G1-G6 conditions must be exported from the DDC molecule-representation branch")
    if Path(cond_meta["source_checkpoint"]).resolve()!=args.baseline_checkpoint.resolve():
        raise ValueError("E0 condition arrays were exported from a different baseline checkpoint")
    if cond_meta.get("coordinate_subset") != rows.coordinate_subset:
        raise ValueError("E0 condition export and G1-G6 use different coordinate subsets")
    if base_ck.get("train_row_hash")!=rows.condition_meta.get("train_row_hash"):
        raise ValueError("E0 conditions and baseline checkpoint use different train rows")
    train_ds=LatentConditionDataset(rows,rows.train_idx)
    loader=DataLoader(train_ds,batch_size=args.batch,shuffle=True,drop_last=True,num_workers=0,collate_fn=collate_rows)
    model=make_generator(args.name,args.cond_kind,cond_dim=512).to(device)
    opt_g=torch.optim.Adam(model.parameters(),lr=args.lr,betas=(0.5,0.999))
    d=sd=opt_d=opt_sd=None
    if args.name in ("g1","g2","g3"):
        d=UnsupervisedDiscriminator().to(device); sd=SupervisedDiscriminator().to(device)
        d.load_state_dict(base_ck["discriminator"],strict=True)
        sd.load_state_dict(base_ck["supervised_discriminator"],strict=True)
        opt_d=torch.optim.Adam(d.parameters(),lr=args.lr,betas=(0.5,0.999))
        opt_sd=torch.optim.Adam(sd.parameters(),lr=args.lr,betas=(0.5,0.999))
    cfg={**vars(args),"data":str(args.data.resolve()),"conditions":str(args.conditions.resolve()),
         "baseline_checkpoint":str(args.baseline_checkpoint.resolve()),"train_row_hash":rows.condition_meta["train_row_hash"],
         "condition_source":"frozen E0 512-d PaperMCF output from the exact baseline checkpoint",
         "molecule_representation":cond_meta.get("molecule_representation"),
         "latent":"raw ChEMBL DDC 512-d; no normalization",
         "generator_objective":("Eq.13 WGAN-GP with D+SD" if d is not None else
             {"g4":"conditional VAE ELBO" ,"g5":"conditional DDPM noise-prediction MSE","g6":"conditional flow-matching velocity MSE"}[args.name]),
         "train_rows":len(rows.train_idx),"dev_rows":len(rows.dev_idx),
         "coordinate_subset":rows.coordinate_subset,
         "dev_pocket_fingerprint":rows.pocket_fingerprint(rows.representatives("dev",args.val_groups)),
         "test_used_for_selection":False}
    (args.out/f"{stem}_config.json").write_text(json.dumps(cfg,indent=2,default=str)+"\n")
    best=float("inf"); best_epoch=-1; step=0; t0=time.time(); hist=args.out/f"{stem}_history.jsonl"
    ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    for epoch in range(1,args.epochs+1):
        model.train()
        if d is not None: d.train(); sd.train()
        dls=[]; gls=[]; comps=[]
        for batch_idx,batch in enumerate(loader):
            x=batch["x"].to(device); c=batch["cond"].to(device); b=len(x)
            if d is not None:
                with torch.no_grad():
                    cc=model.cond(c)
                    z=torch.randn(b,zdim(model),device=device)
                    fake=model(z,c).detach()
                opt_d.zero_grad(set_to_none=True); opt_sd.zero_grad(set_to_none=True)
                ld=-combined_score(d,sd,x,cc).mean()+combined_score(d,sd,fake,cc).mean()
                gp=gradient_penalty(d,sd,x,fake,cc)
                ld=ld+args.lambda_gp*gp
                ld.backward(); opt_d.step(); opt_sd.step()
                if batch_idx%args.n_critic==0:
                    for p in d.parameters(): p.requires_grad_(False)
                    for p in sd.parameters(): p.requires_grad_(False)
                    opt_g.zero_grad(set_to_none=True)
                    z=torch.randn(b,zdim(model),device=device)
                    fake=model(z,c)
                    cg=model.cond(c)
                    lg=-combined_score(d,sd,fake,cg).mean()
                    lg.backward(); opt_g.step()
                    for p in d.parameters(): p.requires_grad_(True)
                    for p in sd.parameters(): p.requires_grad_(True)
                    gls.append(float(lg.detach()))
                dls.append(float(ld.detach())); comps.append(float(gp.detach()))
            elif args.name=="g4":
                recon,mu,logvar=model(x,c)
                rec=F.mse_loss(recon,x)
                kl=-0.5*(1+logvar-mu.pow(2)-logvar.exp()).sum(1).mean()
                loss=rec+args.beta*kl
                opt_g.zero_grad(set_to_none=True); loss.backward()
                opt_g.step()
                gls.append(float(loss.detach())); comps.append(float(kl.detach()))
            else:
                loss=model(x,c)
                opt_g.zero_grad(set_to_none=True); loss.backward()
                opt_g.step()
                gls.append(float(loss.detach()))
            with torch.no_grad():
                for k,v in model.state_dict().items():
                    if v.dtype.is_floating_point: ema[k].mul_(0.999).add_(v.detach(),alpha=0.001)
                    else: ema[k].copy_(v)
            step+=1
            if args.max_steps and step>=args.max_steps: break
        rec={"epoch":epoch,"step":step,"d_loss":float(np.mean(dls)) if dls else None,
             "g_loss":float(np.mean(gls)) if gls else None,"aux_loss":float(np.mean(comps)) if comps else None,
             "elapsed_seconds":time.time()-t0}
        if epoch%args.val_every==0 or epoch==1 or epoch==args.epochs or (args.max_steps and step>=args.max_steps):
            raw={k:v.detach().clone() for k,v in model.state_dict().items()}
            model.load_state_dict(ema)
            val=validate(model,rows,device,args.val_groups,args.val_samples_per_group,
                         steps=args.flow_sample_steps if args.name=="g6" else (args.diffusion_steps if args.name=="g5" else None),seed=args.seed+99)
            model.load_state_dict(raw); rec["validation"]=val
            if val["latent_mmd2"]<best:
                best=val["latent_mmd2"]; best_epoch=epoch
                torch.save({"format":"pamol-generator-e2e-v1","name":args.name,"cond_kind":args.cond_kind,
                            "cond_dim":512,"cond_source":"e0","epoch":epoch,"config":cfg,"validation":val,
                            "model":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                            "ema":{k:v.detach().cpu().clone() for k,v in ema.items()},
                            "critic":d.state_dict() if d is not None else None,
                            "supervised_critic":sd.state_dict() if sd is not None else None},args.out/f"{stem}.pt")
        with hist.open("a") as f: f.write(json.dumps(rec)+"\n")
        print(json.dumps(rec),flush=True)
        if args.max_steps and step>=args.max_steps: break
    torch.save({"format":"pamol-generator-e2e-v1","name":args.name,"cond_kind":args.cond_kind,
                "cond_dim":512,"cond_source":"e0","epoch":epoch,"best_epoch":best_epoch,"config":cfg,
                "model":model.state_dict(),"ema":ema,
                "critic":d.state_dict() if d is not None else None,
                "supervised_critic":sd.state_dict() if sd is not None else None},args.out/f"{stem}_last.pt")
    print(json.dumps({"name":args.name,"best_epoch":best_epoch,"best_dev_latent_mmd2":best,
                      "checkpoint":str(args.out/f"{stem}.pt"),"elapsed_seconds":time.time()-t0},indent=2),flush=True)

if __name__=="__main__": main()

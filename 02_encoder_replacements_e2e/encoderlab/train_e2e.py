from __future__ import annotations
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np,torch

from .data import PocketData
from .joint_models import JointPocketConditioner,pad_sequence_ids,ARM_TO_ID
ROOT=Path(__file__).resolve().parents[2]
import sys;sys.path.insert(0,str(ROOT/"01_paper_faithful_baseline"))
from pamol_baseline.models import PaperGenerator,UnsupervisedDiscriminator,SupervisedDiscriminator,combined_score,gradient_penalty


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def reps_by_group(data,idx,max_groups):
    chosen=[];seen=set()
    for i in idx:
        g=str(data.group[int(i)])
        if g not in seen:seen.add(g);chosen.append(int(i))
        if len(chosen)>=max_groups:break
    return np.asarray(chosen,dtype=np.int64)


def get_latents(data,idx):
    return np.asarray(data.tr["latent"][idx],dtype=np.float32).reshape(len(idx),512)


def mmd2(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if len(x)>512:x=x[np.random.default_rng(0).choice(len(x),512,False)]
    if len(y)>512:y=y[np.random.default_rng(1).choice(len(y),512,False)]
    d=((x[:,None]-x[None])**2).sum(-1);bw=max(float(np.median(d[np.triu_indices(len(x),1)])) if len(x)>1 else 1.,1e-6)
    k=lambda a,b:np.exp(-((a[:,None]-b[None])**2).sum(-1)/bw)
    return float(k(x,x).mean()+k(y,y).mean()-2*k(x,y).mean())


def forward_conditioner(conditioner,data,ids,device):
    batch=data.graph_batch(ids,device=device)
    if conditioner.name in ("bilstm","transformer","esm2","prott5"):
        seqs=[data.train_seq[int(i)] for i in ids];tok,mask=pad_sequence_ids(seqs)
        tok=tok.to(device);mask=mask.to(device)
    else:seqs=tok=mask=None
    return conditioner(batch,seqs=seqs,ids=tok,mask=mask),batch


@torch.no_grad()
def validate(conditioner,generator,data,dev_idx,device,max_groups=100,n_per=4,seed=1234):
    conditioner.eval();generator.eval();chosen=reps_by_group(data,dev_idx,max_groups)
    if not len(chosen):raise RuntimeError("No dev groups after filtering")
    gen=[];real=[]
    for st in range(0,len(chosen),4):
        ids=chosen[st:st+4];c,_=forward_conditioner(conditioner,data,ids,device)
        z=torch.randn(len(ids)*n_per,512,device=device,
                      generator=torch.Generator(device=device).manual_seed(seed+int(ids[0])))
        fake=generator(z,c.repeat_interleave(n_per,0))
        gen.append(fake.cpu().numpy());real.append(get_latents(data,ids))
    return {"latent_mmd2":mmd2(np.concatenate(gen),np.concatenate(real)),
            "n_dev_groups":len(chosen),"n_generated":len(chosen)*n_per}


def load_baseline_parts(baseline_checkpoint,conditioner,generator,d,sd,device):
    ck=torch.load(baseline_checkpoint,map_location="cpu",weights_only=False)
    if ck.get("format")!="pamol-paper-method-baseline-v3":
        raise ValueError("--baseline-checkpoint must be a 01 B0/E0 paper-method checkpoint")
    if ck.get("config",{}).get("molecule_representation")!="ddc":
        raise ValueError("E1-E8 replacement package currently uses the DDC latent/decoder branch; train it from a DDC B0/E0 checkpoint")
    base_cond=ck["conditioner"]
    # The MCF is shared across all encoder replacement arms and starts from E0.
    mcf={k[len("mcf."):]:v for k,v in base_cond.items() if k.startswith("mcf.")}
    conditioner.mcf.load_state_dict(mcf,strict=True)
    # E5-E8 replace only the sequence branch; keep the original HGNN fixed.
    if conditioner.name in ("esm2","prott5","bilstm","transformer"):
        hgnn={k[len("hgnn."):]:v for k,v in base_cond.items() if k.startswith("hgnn.")}
        conditioner.hgnn.load_state_dict(hgnn,strict=True)
        conditioner.hgnn.requires_grad_(False)
        conditioner.hgnn.eval()
    generator.load_state_dict(ck["generator"],strict=True)
    generator.requires_grad_(False);generator.eval()
    d.load_state_dict(ck["discriminator"],strict=True)
    sd.load_state_dict(ck["supervised_discriminator"],strict=True)
    return ck


def main():
    ap=argparse.ArgumentParser(description="Train E1-E8 end-to-end through a frozen B0 generator; train replacement encoder + MCF + D/SD.")
    ap.add_argument("--name",required=True,choices=["gcn","gat","sage","egnn","esm2","prott5","bilstm","transformer"])
    ap.add_argument("--baseline-checkpoint",type=Path,required=True,help="01 B0/E0 checkpoint; B0 generator is frozen during E1-E8 training.")
    ap.add_argument("--data",type=Path,required=True);ap.add_argument("--graph-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--epochs",type=int,default=2000);ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--lr",type=float,default=1e-4);ap.add_argument("--plm-lr",type=float,default=1e-5)
    ap.add_argument("--n-critic",type=int,default=5);ap.add_argument("--lambda-gp",type=float,default=10.)
    ap.add_argument("--val-every",type=int,default=10);ap.add_argument("--val-groups",type=int,default=100)
    ap.add_argument("--val-samples-per-group",type=int,default=4);ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--freeze-plm",action="store_true",help="Freeze ESM2/ProtT5 backbone; projection + MCF remain trainable.")
    ap.add_argument("--lora",action="store_true",help="Use LoRA adapters for ESM2/ProtT5; recommended for ProtT5-XL memory use.")
    ap.add_argument("--max-steps",type=int,default=0)
    args=ap.parse_args()
    if args.batch<2 or args.epochs<1 or args.n_critic<1:ap.error("batch>=2, epochs>=1 and n_critic>=1 required")
    if (args.lora or args.freeze_plm) and args.name not in ("esm2","prott5"):
        ap.error("--lora and --freeze-plm are only valid for ESM2/ProtT5 arms")
    seed_all(args.seed);args.out.mkdir(parents=True,exist_ok=True)
    stem=f"{ARM_TO_ID[args.name]}_e2e"
    for fn in (f"{stem}.pt",f"{stem}_last.pt",f"{stem}_history.jsonl",f"{stem}_config.json"):
        if (args.out/fn).exists():raise FileExistsError(args.out/fn)
    data=PocketData(args.data,args.graph_root)
    train_idx=data.train_idx.copy();dev_idx=data.dev_idx.copy()
    if not len(train_idx) or not len(dev_idx):raise ValueError("Empty train/dev split in shared coord_ok=True subset")
    conditioner=JointPocketConditioner(args.name,freeze_plm=args.freeze_plm,use_lora=args.lora).to(args.device)
    generator=PaperGenerator().to(args.device);d=UnsupervisedDiscriminator().to(args.device);sd=SupervisedDiscriminator().to(args.device)
    base_ck=load_baseline_parts(args.baseline_checkpoint,conditioner,generator,d,sd,args.device)
    if base_ck.get("train_row_hash")!=data.train_row_hash:
        raise ValueError("B0/E0 checkpoint and E1-E8 rows_v2 have different row order/data version")
    if base_ck.get("config",{}).get("coordinate_subset") != data.coordinate_subset:
        raise ValueError("B0/E0 and E1-E8 must use the same coord_ok=True comparison subset")
    # The unchanged HGNN branch in E5-E8 remains frozen. E1-E4 use the new graph encoder.
    plm_ids={id(p) for p in conditioner.plm_parameters() if p.requires_grad}
    other=[p for p in conditioner.parameters() if p.requires_grad and id(p) not in plm_ids]
    plm=[p for p in conditioner.parameters() if p.requires_grad and id(p) in plm_ids]
    groups=[{"params":other,"lr":args.lr}]
    if plm:groups.append({"params":plm,"lr":args.plm_lr})
    opt_cond=torch.optim.Adam(groups,betas=(.5,.999))
    opt_d=torch.optim.Adam(d.parameters(),lr=args.lr,betas=(.5,.999))
    opt_sd=torch.optim.Adam(sd.parameters(),lr=args.lr,betas=(.5,.999))
    row_hash=hashlib.sha256(np.concatenate([train_idx,dev_idx]).astype(np.int64).tobytes()).hexdigest()
    cfg={**vars(args),"arm_id":ARM_TO_ID[args.name],"baseline_checkpoint":str(args.baseline_checkpoint.resolve()),
         "n_train_rows":len(train_idx),"n_dev_rows":len(dev_idx),"train_dev_row_hash":row_hash,
         "coordinate_subset":data.coordinate_subset,
         "molecule_representation":base_ck.get("config",{}).get("molecule_representation","ddc"),
         "dev_pocket_fingerprint":data.pocket_fingerprint(reps_by_group(data,dev_idx,args.val_groups)),
         "generator_frozen":True,
         "unchanged_encoder_branch_frozen":args.name in ("esm2","prott5","bilstm","transformer"),
         "mcf_trainable":True,"discriminators_trainable":True,"lora":args.lora,
         "objective":"encoder/MCF update through frozen B0 generator; D and SD updated with WGAN-GP",
         "test_used_for_training_or_selection":False}
    (args.out/f"{stem}_config.json").write_text(json.dumps(cfg,indent=2,default=str)+"\n")
    hist=args.out/f"{stem}_history.jsonl";best=float("inf");best_epoch=-1;step=0;t0=time.time()
    for epoch in range(1,args.epochs+1):
        conditioner.train();d.train();sd.train();generator.eval()
        if conditioner.hgnn is not None and args.name in ("esm2","prott5","bilstm","transformer"):
            conditioner.hgnn.eval()
        dls=[];els=[];gps=[]
        order=np.random.default_rng(args.seed+epoch).permutation(train_idx)
        for batch_idx,st in enumerate(range(0,len(order),args.batch)):
            ids=order[st:st+args.batch]
            if len(ids)<2:continue
            # Update D and SD using the frozen B0 generator and detached new condition.
            with torch.no_grad():
                c_det,b=forward_conditioner(conditioner,data,ids,args.device)
                real=b["latent"];z=torch.randn(len(ids),512,device=args.device)
                fake=generator(z,c_det).detach()
            opt_d.zero_grad(set_to_none=True);opt_sd.zero_grad(set_to_none=True)
            rs=combined_score(d,sd,real,c_det);fs=combined_score(d,sd,fake,c_det)
            gp=gradient_penalty(d,sd,real,fake,c_det)
            d_loss=-rs.mean()+fs.mean()+args.lambda_gp*gp
            d_loss.backward();opt_d.step();opt_sd.step()
            # Encoder/MCF update: G weights are frozen, but gradient flows through G to Fp.
            if batch_idx%args.n_critic==0:
                for p in d.parameters():p.requires_grad_(False)
                for p in sd.parameters():p.requires_grad_(False)
                opt_cond.zero_grad(set_to_none=True)
                c,b=forward_conditioner(conditioner,data,ids,args.device)
                z=torch.randn(len(ids),512,device=args.device);fake=generator(z,c)
                e_loss=-combined_score(d,sd,fake,c).mean()
                e_loss.backward();opt_cond.step()
                for p in d.parameters():p.requires_grad_(True)
                for p in sd.parameters():p.requires_grad_(True)
                els.append(float(e_loss.detach()))
            dls.append(float(d_loss.detach()));gps.append(float(gp.detach()));step+=1
            if args.max_steps and step>=args.max_steps:break
        rec={"epoch":epoch,"step":step,"d_loss":float(np.mean(dls)) if dls else None,
             "encoder_loss":float(np.mean(els)) if els else None,"gradient_penalty":float(np.mean(gps)) if gps else None,
             "elapsed_seconds":time.time()-t0}
        if epoch%args.val_every==0 or epoch==1 or epoch==args.epochs or (args.max_steps and step>=args.max_steps):
            val=validate(conditioner,generator,data,dev_idx,args.device,args.val_groups,args.val_samples_per_group,args.seed+999)
            rec["validation"]=val
            if val["latent_mmd2"]<best:
                best=val["latent_mmd2"];best_epoch=epoch
                torch.save({"format":"pamol-encoder-e2e-v1","arm":ARM_TO_ID[args.name],"name":args.name,
                            "epoch":epoch,"train_row_hash":data.train_row_hash,"config":cfg,"validation":val,
                            "conditioner":conditioner.state_dict(),"generator":generator.state_dict(),
                            "discriminator":d.state_dict(),"supervised_discriminator":sd.state_dict()},args.out/f"{stem}.pt")
        with hist.open("a") as f:f.write(json.dumps(rec)+"\n")
        print(json.dumps(rec),flush=True)
        if args.max_steps and step>=args.max_steps:break
    torch.save({"format":"pamol-encoder-e2e-v1","arm":ARM_TO_ID[args.name],"name":args.name,
                "epoch":epoch,"best_epoch":best_epoch,"train_row_hash":data.train_row_hash,"config":cfg,
                "conditioner":conditioner.state_dict(),"generator":generator.state_dict(),
                "discriminator":d.state_dict(),"supervised_discriminator":sd.state_dict()},args.out/f"{stem}_last.pt")
    print(json.dumps({"arm":ARM_TO_ID[args.name],"best_epoch":best_epoch,"best_dev_latent_mmd2":best,
                      "checkpoint":str(args.out/f"{stem}.pt"),"elapsed_seconds":time.time()-t0},indent=2),flush=True)

if __name__=="__main__":main()

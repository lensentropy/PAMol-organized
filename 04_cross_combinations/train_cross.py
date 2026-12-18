from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT/"01_paper_faithful_baseline"))
sys.path.insert(0,str(ROOT/"02_encoder_replacements_e2e"))
sys.path.insert(0,str(ROOT/"03_generator_replacements_e2e"))
from pamol_baseline.models import (PaperGenerator,UnsupervisedDiscriminator,SupervisedDiscriminator,
                                   combined_score,gradient_penalty)
from encoderlab.data import PocketData
from encoderlab.joint_models import JointPocketConditioner,pad_sequence_ids
from generatorlab.models import make_generator


def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)


def get_conditioner_batch(cond,data,ids,device):
    b=data.graph_batch(ids,device=device)
    if cond.name in ("bilstm","transformer","esm2","prott5"):
        seqs=[data.train_seq[int(i)] for i in ids]
        tok,mask=pad_sequence_ids(seqs);tok=tok.to(device);mask=mask.to(device)
    else:seqs=tok=mask=None
    return cond(b,seqs=seqs,ids=tok,mask=mask),b


def main():
    ap=argparse.ArgumentParser(description="Jointly fine-tune selected encoder and generator on train+dev, then evaluate test once.")
    ap.add_argument("--selection-manifest",type=Path,required=True,help="selected_from_dev.json created by select_dev.py")
    ap.add_argument("--encoder-checkpoint",type=Path,required=True)
    ap.add_argument("--generator",choices=["b0","g1","g2","g3","g4","g5","g6"],required=True)
    ap.add_argument("--generator-checkpoint",type=Path,default=None)
    ap.add_argument("--data",type=Path,required=True);ap.add_argument("--graph-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--epochs",type=int,default=50);ap.add_argument("--batch",type=int,default=8)
    ap.add_argument("--lr",type=float,default=5e-5);ap.add_argument("--n-critic",type=int,default=5)
    ap.add_argument("--lambda-gp",type=float,default=10.);ap.add_argument("--beta",type=float,default=.1)
    ap.add_argument("--seed",type=int,default=0);ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--exclude-dev",action="store_false",dest="include_dev",help="Train on train split only; default refits on train+dev after selection.")
    ap.set_defaults(include_dev=True);ap.add_argument("--max-steps",type=int,default=0)
    args=ap.parse_args();seed_all(args.seed);args.out.mkdir(parents=True,exist_ok=True)
    selection=json.loads(args.selection_manifest.read_text())
    if selection.get("selection_split")!="dev":raise ValueError("Cross combinations must be selected from dev")
    if selection.get("coordinate_subset")!="coord_ok_true":raise ValueError("Selection manifest must use the shared coord_ok=True subset")
    # The checkpoint itself is authoritative for the encoder arm; pair membership is checked after loading it.
    enc_ck=torch.load(args.encoder_checkpoint,map_location="cpu",weights_only=False)
    if enc_ck.get("format") not in ("pamol-encoder-e2e-v1","pamol-paper-method-baseline-v3"):
        raise ValueError("Encoder checkpoint must be B0/E0 or E0/E1-E8 E2E checkpoint")
    enc_name="e0" if enc_ck.get("format")=="pamol-paper-method-baseline-v3" else enc_ck["name"]
    if enc_ck.get("config",{}).get("molecule_representation","ddc")!="ddc":
        raise ValueError("Cross-combination pipeline currently requires the DDC representation branch")
    encoder_id="E0" if enc_name=="e0" else enc_ck.get("arm")
    generator_id="B0" if args.generator=="b0" else args.generator.upper()
    selected_cell=next((c for c in selection.get("cross_combinations",[]) if c.get("encoder")==encoder_id and c.get("generator")==generator_id),None)
    if selected_cell is None or not selected_cell.get("requires_joint_finetune",False):
        raise ValueError(f"Combination {encoder_id}-{generator_id} was not selected for joint training by this dev manifest")
    data=PocketData(args.data,args.graph_root,load_test=False)
    if enc_ck.get("train_row_hash")!=data.train_row_hash:
        raise ValueError("Selected encoder checkpoint and cross-training rows_v2 differ")
    if selection.get("train_row_hash") != data.train_row_hash:
        raise ValueError("Dev selection manifest and cross-training rows_v2 differ")
    # Recreate the same first-row-per-group dev representatives used by the samplers.
    selected_dev_rows=[]; seen_dev_groups=set()
    for row_id in data.dev_idx:
        group=str(data.group[int(row_id)])
        if group not in seen_dev_groups:
            seen_dev_groups.add(group); selected_dev_rows.append(int(row_id))
        if len(selected_dev_rows) >= int(selection.get("dev_pockets", 0)):
            break
    if not selected_dev_rows or data.pocket_fingerprint(selected_dev_rows) != selection.get("dev_pocket_fingerprint"):
        raise ValueError("Dev selection manifest pocket fingerprint does not match current coord_ok=True dev representatives")
    if enc_ck.get("config",{}).get("coordinate_subset") != "coord_ok_true":
        raise ValueError("Selected encoder checkpoint was not trained on the shared coord_ok=True subset")
    freeze_plm=bool(enc_ck.get("config",{}).get("freeze_plm",False))
    use_lora=bool(enc_ck.get("config",{}).get("lora",False))
    conditioner=JointPocketConditioner(enc_name,freeze_plm=freeze_plm,use_lora=use_lora).to(args.device)
    conditioner.load_state_dict(enc_ck["conditioner"],strict=True)
    if enc_name in ("esm2","prott5","bilstm","transformer") and conditioner.hgnn is not None:
        conditioner.hgnn.requires_grad_(False)
        conditioner.hgnn.eval()
    if args.generator=="b0":
        generator=PaperGenerator().to(args.device);generator.load_state_dict(enc_ck["generator"],strict=True)
        gen_name="b0";gen_cond_kind=None
    else:
        if args.generator_checkpoint is None:ap.error("--generator-checkpoint is required for G1-G6")
        gen_ck=torch.load(args.generator_checkpoint,map_location="cpu",weights_only=False)
        if gen_ck.get("format")!="pamol-generator-e2e-v1" or gen_ck.get("name")!=args.generator:
            raise ValueError("Generator checkpoint/name mismatch")
        gen_cond_kind=gen_ck["cond_kind"]
        if gen_ck.get("config",{}).get("train_row_hash") != data.train_row_hash:
            raise ValueError("Generator checkpoint and cross-training rows_v2 differ")
        if gen_ck.get("config",{}).get("coordinate_subset") != "coord_ok_true":
            raise ValueError("Generator checkpoint was not trained on the shared coord_ok=True subset")
        generator=make_generator(args.generator,gen_cond_kind,cond_dim=512).to(args.device)
        generator.load_state_dict(gen_ck.get("ema",gen_ck["model"]),strict=True)
        gen_name=args.generator
    if args.include_dev:
        idx=np.sort(np.concatenate([data.train_idx,data.dev_idx])).astype(np.int64)
    else:
        idx=data.train_idx.copy()
    if len(idx)<2:raise ValueError("Not enough rows for cross training")
    d=sd=od=osd=None
    if gen_name in ("b0","g1","g2","g3"):
        d=UnsupervisedDiscriminator().to(args.device);sd=SupervisedDiscriminator().to(args.device)
        if enc_ck.get("discriminator") is not None:d.load_state_dict(enc_ck["discriminator"],strict=True)
        if enc_ck.get("supervised_discriminator") is not None:sd.load_state_dict(enc_ck["supervised_discriminator"],strict=True)
        od=torch.optim.Adam(d.parameters(),lr=args.lr,betas=(.5,.999))
        osd=torch.optim.Adam(sd.parameters(),lr=args.lr,betas=(.5,.999))
    opt=torch.optim.Adam(list(conditioner.parameters())+list(generator.parameters()),lr=args.lr,betas=(.5,.999))
    cfg={**vars(args),"encoder":enc_name,"encoder_id":encoder_id,"generator":gen_name,"generator_id":generator_id,
         "selection_manifest":str(args.selection_manifest.resolve()),"generator_cond_kind":gen_cond_kind,
         "train_rows":len(idx),"train_row_hash":data.train_row_hash,"coordinate_subset":data.coordinate_subset,
         "molecule_representation":enc_ck.get("config",{}).get("molecule_representation","ddc"),
         "freeze_plm":freeze_plm,"lora":use_lora,"training_after_dev_selection":"train+dev" if args.include_dev else "train only",
         "test_used":False,"objective":"Eq.13 WGAN-GP for B0/G1-G3; native ELBO/DDPM/flow objective for G4-G6"}
    (args.out/"cross_config.json").write_text(json.dumps(cfg,indent=2,default=str)+"\n")
    hist=args.out/"history.jsonl";step=0;t0=time.time()
    for ep in range(1,args.epochs+1):
        conditioner.train();generator.train()
        if enc_name in ("esm2","prott5","bilstm","transformer") and conditioner.hgnn is not None:
            conditioner.hgnn.eval()
        order=np.random.default_rng(args.seed+ep).permutation(idx)
        dloss=[];gloss=[]
        for batch_idx,st in enumerate(range(0,len(order),args.batch)):
            ids=order[st:st+args.batch]
            if len(ids)<2:continue
            if d is not None:
                # Critic update uses a detached pocket condition.
                with torch.no_grad():
                    c_det,b=get_conditioner_batch(conditioner,data,ids,args.device);x=b["latent"]
                    cc=generator.cond(c_det) if hasattr(generator,"cond") else c_det
                    z=torch.randn(len(ids),512,device=args.device);fake=generator(z,c_det).detach()
                od.zero_grad(set_to_none=True);osd.zero_grad(set_to_none=True)
                ld=-combined_score(d,sd,x,cc).mean()+combined_score(d,sd,fake,cc).mean()
                gp=gradient_penalty(d,sd,x,fake,cc);ld=ld+args.lambda_gp*gp
                ld.backward();od.step();osd.step();dloss.append(float(ld.detach()))
                if batch_idx%args.n_critic==0:
                    for p in d.parameters():p.requires_grad_(False)
                    for p in sd.parameters():p.requires_grad_(False)
                    opt.zero_grad(set_to_none=True)
                    c,b=get_conditioner_batch(conditioner,data,ids,args.device)
                    z=torch.randn(len(ids),512,device=args.device);fake=generator(z,c)
                    cc=generator.cond(c) if hasattr(generator,"cond") else c
                    lg=-combined_score(d,sd,fake,cc).mean();lg.backward()
                    opt.step()
                    for p in d.parameters():p.requires_grad_(True)
                    for p in sd.parameters():p.requires_grad_(True)
                    gloss.append(float(lg.detach()))
            else:
                # Native generator objectives; gradients flow through the selected encoder and MCF.
                c,b=get_conditioner_batch(conditioner,data,ids,args.device);x=b["latent"]
                if gen_name=="g4":
                    recon,mu,logvar=generator(x,c)
                    rec=F.mse_loss(recon,x);kl=-.5*(1+logvar-mu.pow(2)-logvar.exp()).sum(1).mean()
                    loss=rec+args.beta*kl
                else:
                    loss=generator(x,c)
                opt.zero_grad(set_to_none=True);loss.backward()
                opt.step();gloss.append(float(loss.detach()))
            step+=1
            if args.max_steps and step>=args.max_steps:break
        rec={"epoch":ep,"step":step,"d_loss":float(np.mean(dloss)) if dloss else None,
             "joint_generator_loss":float(np.mean(gloss)) if gloss else None,"elapsed_seconds":time.time()-t0}
        with hist.open("a") as f:f.write(json.dumps(rec)+"\n")
        print(json.dumps(rec),flush=True)
        if args.max_steps and step>=args.max_steps:break
    torch.save({"format":"pamol-cross-e2e-v1","encoder":enc_name,"generator":gen_name,
                "generator_cond_kind":gen_cond_kind,"train_row_hash":data.train_row_hash,
                "conditioner":conditioner.state_dict(),
                "generator_state":generator.state_dict(),"discriminator":d.state_dict() if d is not None else None,
                "supervised_discriminator":sd.state_dict() if sd is not None else None,
                "config":cfg,"epochs_completed":ep},args.out/"cross_final.pt")
    print(json.dumps({"checkpoint":str(args.out/"cross_final.pt"),"encoder":enc_name,"generator":gen_name,
                      "elapsed_seconds":time.time()-t0},indent=2))

if __name__=="__main__":main()

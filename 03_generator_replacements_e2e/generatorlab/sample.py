from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .data import GeneratorData
from .models import make_generator
from .train_generator import sample_model, zdim


def permute_groups(groups,seed):
    groups=np.asarray(groups); rng=np.random.default_rng(seed)
    order=np.arange(len(groups))
    for _ in range(100):
        rng.shuffle(order)
        if np.all(groups[order]!=groups): return order
    return np.roll(np.arange(len(groups)),1)


def main():
    ap=argparse.ArgumentParser(description="Generate raw DDC latent candidates from a G1-G6 checkpoint.")
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--conditions",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--split",choices=["dev"],default="dev")
    ap.add_argument("--attempts",type=int,default=1000)
    ap.add_argument("--dev-groups",type=int,default=100)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--cond-mode",choices=["correct","wrong","none"],default="correct")
    ap.add_argument("--steps",type=int,default=0)
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--use-raw",action="store_true")
    args=ap.parse_args()
    if args.attempts<1: ap.error("attempts must be positive")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    if ck.get("format")!="pamol-generator-e2e-v1": raise ValueError("Not a G1-G6 E2E checkpoint")
    model=make_generator(ck["name"],ck["cond_kind"],cond_dim=512).to(args.device)
    model.load_state_dict(ck["model"] if args.use_raw else ck.get("ema",ck["model"]))
    model.eval(); rows=GeneratorData(args.data,args.conditions)
    if ck.get("config",{}).get("coordinate_subset") != rows.coordinate_subset:
        raise ValueError("Generator checkpoint and sampling use different coordinate subsets")
    if args.split=="test":
        idx=np.arange(len(rows.test_x)); conds=rows.test_cond.copy(); groups=rows.test_group
        source_rows=rows.te
    else:
        idx=rows.representatives("dev",args.dev_groups); conds=rows.cond[idx].copy(); groups=rows.group[idx]
        source_rows=rows.tr
    if args.cond_mode=="none": conds=np.zeros_like(conds)
    elif args.cond_mode=="wrong":
        perm=permute_groups(groups,args.seed+12345); conds=conds[perm]
    expected_hash=ck.get("config",{}).get("train_row_hash")
    if expected_hash is not None and expected_hash!=rows.condition_meta.get("train_row_hash"):
        raise ValueError("Generator checkpoint and E0 condition/data version differ")
    n=len(idx); latent=np.zeros((n*args.attempts,512),np.float32)
    out_rows=np.repeat(idx,args.attempts); attempts=np.tile(np.arange(args.attempts),n)
    t0=time.time(); zdim_=zdim(model); step_arg=args.steps if args.steps>0 else None;targets=[]
    for j,row in enumerate(idx):
        target_t0=time.time();c=torch.from_numpy(conds[j]).to(args.device)[None].repeat(args.attempts,1)
        gen=torch.Generator(device=args.device).manual_seed(args.seed*1000003+int(row)*1009)
        z=torch.randn(args.attempts,zdim_,device=args.device,generator=gen)
        with torch.no_grad(): out=sample_model(model,z,c,steps=step_arg)
        latent[j*args.attempts:(j+1)*args.attempts]=out.float().cpu().numpy()
        targets.append({"pdb_path":str(source_rows["pdb_path"][row]) if "pdb_path" in source_rows.files else str(row),
                        "group":str(groups[j]),"attempts":args.attempts,"seconds":time.time()-target_t0})
        if (j+1)%10==0: print(f"{j+1}/{n} pockets sampled",flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    np.save(args.out/"latents.npy",latent)
    df=pd.DataFrame({"row_index":out_rows,"attempt":attempts,"group":np.repeat(groups,args.attempts)})
    if "pdb_path" in source_rows.files: df["pdb_path"]=np.repeat([str(source_rows["pdb_path"][i]) for i in idx],args.attempts)
    df.to_csv(args.out/"attempts.csv",index=False)
    meta={"checkpoint":str(args.checkpoint.resolve()),"name":ck["name"],"encoder":"E0",
          "generator":ck["name"].upper(),"cond_kind":ck["cond_kind"],
          "condition_source":"frozen E0 512-d","split":args.split,"cond_mode":args.cond_mode,
          "attempts_per_row":args.attempts,"n_rows":n,"n_groups":int(len(np.unique(groups))),
          "seed":args.seed,"steps":step_arg,"use_raw":args.use_raw,
          "latent":"raw DDC scale; no inverse normalization needed","seconds":time.time()-t0,
          "coordinate_subset":rows.coordinate_subset,"pocket_fingerprint":rows.pocket_fingerprint(idx),
          "train_row_hash":rows.condition_meta.get("train_row_hash"),
          "n_coord_ok":int(rows.coord_ok.sum()),"n_coord_fallback":int((~rows.coord_ok).sum())}
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    manifest={"protocol":"fixed-attempts-dev","mean_seconds_per_target":float(np.mean([x["seconds"] for x in targets])),
              "targets":targets}
    (args.out/"sampling_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(meta,indent=2))

if __name__=="__main__": main()

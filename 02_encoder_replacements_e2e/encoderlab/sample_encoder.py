from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from .data import PocketData
from .joint_models import JointPocketConditioner,pad_sequence_ids,ARM_TO_ID
ROOT=Path(__file__).resolve().parents[2]
import sys;sys.path.insert(0,str(ROOT/"01_paper_faithful_baseline"))
from pamol_baseline.models import PaperGenerator

def main():
    ap=argparse.ArgumentParser(description="Sample a trained E0/E1-E8 joint checkpoint on dev only.")
    ap.add_argument("--checkpoint",type=Path,required=True);ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--graph-root",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--split",choices=["dev"],default="dev");ap.add_argument("--attempts",type=int,default=1000)
    ap.add_argument("--dev-groups",type=int,default=100);ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=ap.parse_args()
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    name=ck["name"];model=JointPocketConditioner(name,freeze_plm=bool(ck.get("config",{}).get("freeze_plm",False)),use_lora=bool(ck.get("config",{}).get("lora",False))).to(args.device)
    model.load_state_dict(ck["conditioner"],strict=True);model.eval()
    gen=PaperGenerator().to(args.device);gen.load_state_dict(ck["generator"],strict=True);gen.eval()
    data=PocketData(args.data,args.graph_root,load_test=False)
    if ck.get("train_row_hash")!=data.train_row_hash:raise ValueError("Encoder checkpoint and dev rows_v2 differ")
    if ck.get("config",{}).get("coordinate_subset") != "coord_ok_true":
        raise ValueError("Encoder checkpoint was not trained on the shared coord_ok=True subset")
    dev_idx=data.dev_idx.copy()
    chosen=[];seen=set()
    for i in dev_idx:
        g=str(data.group[i])
        if g not in seen:seen.add(g);chosen.append(int(i))
        if len(chosen)>=args.dev_groups:break
    if not chosen:raise RuntimeError("No dev groups available")
    latent=np.zeros((len(chosen)*args.attempts,512),np.float32);rows=[];at=[];groups=[];keys=[]
    t0=time.time();targets=[]
    for j,i in enumerate(chosen):
        target_t0=time.time();b=data.graph_batch([i],device=args.device)
        if name in ("bilstm","transformer","esm2","prott5"):
            seqs=[data.train_seq[i]];ids,mask=pad_sequence_ids(seqs);ids=ids.to(args.device);mask=mask.to(args.device)
        else:seqs=ids=mask=None
        with torch.no_grad():c=model(b,seqs=seqs,ids=ids,mask=mask)
        z=torch.randn(args.attempts,512,device=args.device,
                      generator=torch.Generator(device=args.device).manual_seed(args.seed*1000003+i*1009))
        with torch.no_grad():x=gen(z,c.repeat(args.attempts,1))
        latent[j*args.attempts:(j+1)*args.attempts]=x.cpu().numpy()
        rows.extend([i]*args.attempts);at.extend(range(args.attempts));groups.extend([str(data.group[i])]*args.attempts)
        keys.extend([str(data.train_keys[i])]*args.attempts)
        targets.append({"pdb_path":str(data.tr["pdb_path"][i]),"group":str(data.group[i]),
                        "attempts":args.attempts,"seconds":time.time()-target_t0})
        if (j+1)%10==0:print(f"{j+1}/{len(chosen)} dev groups",flush=True)
    args.out.mkdir(parents=True,exist_ok=True);np.save(args.out/"latents.npy",latent)
    pdbs=[str(data.tr["pdb_path"][i]) for i in chosen]
    pd.DataFrame({"row_index":rows,"attempt":at,"group":groups,"key":keys,
                  "pdb_path":np.repeat(pdbs,args.attempts)}).to_csv(args.out/"attempts.csv",index=False)
    meta={"checkpoint":str(args.checkpoint.resolve()),"name":name,"encoder":ARM_TO_ID[name],"generator":"B0",
          "split":"dev","cond_mode":"correct",
          "attempts_per_row":args.attempts,"n_rows":len(chosen),"n_groups":len(chosen),"seed":args.seed,
          "seconds":time.time()-t0,"coordinate_subset":data.coordinate_subset,
          "pocket_fingerprint":data.pocket_fingerprint(chosen),"train_row_hash":data.train_row_hash,
          "n_coord_ok":int(data.coord_ok.sum()),"n_coord_fallback":int((~data.coord_ok).sum())}
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    manifest={"protocol":"fixed-attempts-dev","mean_seconds_per_target":float(np.mean([x["seconds"] for x in targets])),
              "targets":targets}
    (args.out/"sampling_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(meta,indent=2))

if __name__=="__main__":main()

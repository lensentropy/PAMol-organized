from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from .data import PocketData
from .models import PocketConditioner,PaperGenerator
from .molecule_decoding import (load_paper_decoder_checkpoint, assert_same_projector_state,
                                decode_latent_batch)


def relative_pocket_stem(pdb_path):
    path=Path(str(pdb_path).replace("\\", "/"))
    if path.is_absolute():
        parts=list(path.parts)
        for anchor in ("test_data","train_data","dev_data"):
            if anchor in parts:
                path=Path(*parts[parts.index(anchor)+1:]);break
        else:path=Path(*parts[-2:])
    return path.with_suffix("")


def main():
    ap=argparse.ArgumentParser(description="Fixed-budget dev sampler for E0/B0 model selection; final test uses sample.py official loop.")
    ap.add_argument("--checkpoint",type=Path,required=True);ap.add_argument("--data-root",type=Path,required=True)
    ap.add_argument("--graph-root",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--paper-decoder-checkpoint",type=Path,default=None,
                    help="Required for paper mode to decode generated 512-d F_m vectors into SMILES.")
    ap.add_argument("--attempts",type=int,default=1000);ap.add_argument("--dev-groups",type=int,default=100)
    ap.add_argument("--seed",type=int,default=0);ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=ap.parse_args()
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    if ck.get("format")!="pamol-paper-method-baseline-v3":raise ValueError("Expected B0/E0 paper-method checkpoint")
    rep=ck.get("config",{}).get("molecule_representation")
    if rep not in ("paper","ddc"):raise ValueError(f"Unknown checkpoint molecule representation: {rep}")
    conditioner=PocketConditioner().to(args.device);generator=PaperGenerator().to(args.device)
    conditioner.load_state_dict(ck["conditioner"],strict=True);generator.load_state_dict(ck["generator"],strict=True)
    conditioner.eval();generator.eval();data=PocketData(args.data_root,args.graph_root,molecule_representation=rep)
    paper_decoder = paper_vocab = None
    if rep == "paper":
        if args.paper_decoder_checkpoint is None:
            raise ValueError("--paper-decoder-checkpoint is required for paper-mode dev SMILES evaluation")
        _, paper_decoder, paper_vocab, paper_ck = load_paper_decoder_checkpoint(args.paper_decoder_checkpoint, args.device)
        assert_same_projector_state(ck["molecule_encoder"], paper_ck["projector_state_dict"])
        if paper_ck.get("config", {}).get("rows_v2_sha256") != data.train_row_hash:
            raise ValueError("Paper decoder and baseline were trained from different rows_v2.npz files")
    if ck.get("train_row_hash")!=data.train_row_hash:raise ValueError("Checkpoint and dev rows_v2 differ")
    if ck.get("config",{}).get("coordinate_subset") != data.coordinate_subset:
        raise ValueError("B0/E0 checkpoint was not trained on the shared coord_ok=True subset")
    chosen=data.target_groups_representatives("dev",args.dev_groups)
    if not len(chosen):raise RuntimeError("No dev pocket groups")
    vectors=np.zeros((len(chosen)*args.attempts,512),np.float32);rows=[];attempt=[];groups=[];pdbs=[];keys=[]
    t0=time.time();targets=[]
    for j,i in enumerate(chosen):
        target_t0=time.time();b=data.graph_batch([int(i)],device=args.device)
        with torch.no_grad():c=conditioner(b)
        gen=torch.Generator(device=args.device).manual_seed(args.seed*1000003+int(i)*1009)
        z=torch.randn(args.attempts,512,device=args.device,generator=gen)
        with torch.no_grad():x=generator(z,c.repeat(args.attempts,1))
        vectors[j*args.attempts:(j+1)*args.attempts]=x.cpu().numpy()
        rows.extend([int(i)]*args.attempts);attempt.extend(range(args.attempts))
        groups.extend([str(data.group[i])]*args.attempts);pdbs.extend([str(data.tr["pdb_path"][i])]*args.attempts)
        keys.extend([str(data.tr["pdb_path"][i]).split("/")[0]]*args.attempts)
        targets.append({"pdb_path":str(data.tr["pdb_path"][i]),"group":str(data.group[i]),
                        "attempts":args.attempts,"seconds":time.time()-target_t0})
        if (j+1)%10==0:print(f"{j+1}/{len(chosen)} dev groups",flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    vector_name="latents.npy" if rep=="ddc" else "molecule_features_512d.npy"
    np.save(args.out/vector_name,vectors)
    if rep == "paper":
        decoded = []
        for start in range(0, len(vectors), 256):
            z_batch = torch.as_tensor(vectors[start:start + 256], dtype=torch.float32, device=args.device)
            decoded.extend(decode_latent_batch(paper_decoder, z_batch, paper_vocab, max_length=160))
        (args.out / "smiles.json").write_text(json.dumps(decoded, ensure_ascii=False) + "\n", encoding="utf-8")
        smiles_root=args.out/"proteins"
        for j,row_idx in enumerate(chosen):
            lo=j*args.attempts;hi=(j+1)*args.attempts
            valid_smiles=[x for x in decoded[lo:hi] if x is not None]
            target=smiles_root/Path(str(relative_pocket_stem(data.tr["pdb_path"][int(row_idx)]))+".smiles.json")
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(valid_smiles,ensure_ascii=False)+"\n",encoding="utf-8")
    pd.DataFrame({"row_index":rows,"attempt":attempt,"group":groups,"key":keys,"pdb_path":pdbs}).to_csv(args.out/"attempts.csv",index=False)
    meta={"checkpoint":str(args.checkpoint.resolve()),"encoder":"E0","generator":"B0","split":"dev",
          "cond_mode":"correct","molecule_representation":rep,"vector_file":vector_name,
          "attempts_per_row":args.attempts,"n_rows":len(chosen),"n_groups":len(chosen),
          "seed":args.seed,"seconds":time.time()-t0,"coordinate_subset":data.coordinate_subset,
          "paper_decoder_checkpoint":str(args.paper_decoder_checkpoint.resolve()) if args.paper_decoder_checkpoint else None,
          "paper_decoder_provenance":"supplementary implementation; not supplied by original PAMol paper/public GitHub" if rep=="paper" else None,
          "pocket_fingerprint":data.pocket_fingerprint(chosen),"train_row_hash":data.train_row_hash,
          "n_coord_ok":int(data.coord_ok.sum()),"n_coord_fallback":int((~data.coord_ok).sum())}
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    manifest={"protocol":"fixed-attempts-dev","mean_seconds_per_target":float(np.mean([x["seconds"] for x in targets])),
              "targets":targets}
    (args.out/"sampling_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(meta,indent=2))

if __name__=="__main__":main()

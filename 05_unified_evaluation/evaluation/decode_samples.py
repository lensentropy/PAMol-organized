from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from rdkit import Chem,RDLogger
RDLogger.DisableLog("rdApp.*")


def relative_stem(pdb_path):
    p=Path(str(pdb_path).replace("\\","/"))
    if p.is_absolute():
        parts=list(p.parts)
        for anchor in ("test_data","train_data","dev_data"):
            if anchor in parts:
                p=Path(*parts[parts.index(anchor)+1:]);break
        else:p=Path(*parts[-2:])
    return p.with_suffix("")


def main():
    ap=argparse.ArgumentParser(description="Decode sampled 512-d DDC latents and regroup SMILES by pocket.")
    ap.add_argument("--latents",type=Path,required=True);ap.add_argument("--attempts",type=Path,required=True)
    ap.add_argument("--ddc-root",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--ddc-version",choices=["chembl","moses"],default="chembl")
    ap.add_argument("--batch-size",type=int,default=256)
    args=ap.parse_args()
    sys.path.insert(0,str(args.ddc_root.resolve()))
    from ddc_pub import ddc_v3 as ddc
    model_path=args.ddc_root/"ddc_pub"/f"{args.ddc_version}_pretrained"
    model=ddc.DDC(model_name=str(model_path))
    lat=np.load(args.latents,mmap_mode="r").reshape(-1,512)
    att=pd.read_csv(args.attempts)
    if len(att)!=len(lat):raise ValueError(f"attempts rows {len(att)} != latent rows {len(lat)}")
    if "pdb_path" not in att:raise KeyError("attempts.csv must contain pdb_path")
    out_root=args.out/"proteins";out_root.mkdir(parents=True,exist_ok=True)
    records=[];decode_targets=[];t0=time.time()
    source_manifest_path=args.attempts.parent/"sampling_manifest.json"
    source_manifest=json.loads(source_manifest_path.read_text()) if source_manifest_path.is_file() else {}
    source_by_pdb={str(x.get("pdb_path")):x for x in source_manifest.get("targets",[])}
    for pdb_path,sub in att.groupby("pdb_path",sort=False):
        target_t0=time.time();idx=sub.index.to_numpy(dtype=np.int64);smiles=[];valid_count=0
        for start in range(0,len(idx),args.batch_size):
            ii=idx[start:start+args.batch_size]
            res=model.predict_batch(np.asarray(lat[ii],dtype=np.float32),temp=0)
            if res is None:continue
            decoded,_=res
            for smi in decoded:
                if isinstance(smi,str) and 20<len(smi)<120 and Chem.MolFromSmiles(smi) is not None:
                    smiles.append(smi);valid_count+=1
        stem=relative_stem(pdb_path)
        target=out_root/f"{stem}.latent";target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(smiles,ensure_ascii=False),encoding="utf-8")
        decode_seconds=time.time()-target_t0
        src=source_by_pdb.get(str(pdb_path),{})
        generation_seconds=src.get("seconds")
        total_seconds=(float(generation_seconds)+decode_seconds) if generation_seconds is not None else decode_seconds
        decode_targets.append({"pdb_path":str(pdb_path),"group":str(sub["group"].iloc[0]) if "group" in sub else None,
                               "attempts":int(src.get("attempts",len(idx))),"generation_seconds":generation_seconds,
                               "decode_seconds":decode_seconds,"seconds":total_seconds})
        records.append({"pdb_path":str(pdb_path),"output":str(target),"n_attempts":len(idx),
                        "n_decoded_valid":valid_count,"decode_seconds":decode_seconds})
        print(f"{pdb_path}: {valid_count}/{len(idx)} valid decoded",flush=True)
    meta={"latents":str(args.latents.resolve()),"attempts":str(args.attempts.resolve()),
          "ddc_version":args.ddc_version,"n_pockets":len(records),"seconds":time.time()-t0,"pockets":records}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"decode_manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    times=[x["seconds"] for x in decode_targets if x.get("seconds") is not None]
    sampling_manifest={"protocol":"fixed-attempts-dev+DDC-decode",
                       "mean_seconds_per_target":float(np.mean(times)) if times else None,
                       "targets":decode_targets}
    (args.out/"sampling_manifest.json").write_text(json.dumps(sampling_manifest,indent=2)+"\n")
    parent_meta=args.attempts.parent/"meta.json"
    if parent_meta.is_file():
        src=json.loads(parent_meta.read_text());src.update({"decode_manifest":str((args.out/"decode_manifest.json").resolve()),
            "sampling_manifest":str((args.out/"sampling_manifest.json").resolve()),
            "n_pockets_decoded":len(records)})
        (args.out/"meta.json").write_text(json.dumps(src,indent=2)+"\n")
    print(json.dumps({k:v for k,v in meta.items() if k!="pockets"},indent=2))

if __name__=="__main__":main()

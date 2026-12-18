from __future__ import annotations
import argparse,json,sys,time,hashlib
from pathlib import Path
import numpy as np,torch
from rdkit import Chem,RDLogger
RDLogger.DisableLog("rdApp.*")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"01_paper_faithful_baseline"));sys.path.insert(0,str(ROOT/"02_encoder_replacements_e2e"));sys.path.insert(0,str(ROOT/"03_generator_replacements_e2e"))
from pamol_baseline.models import PaperGenerator
from encoderlab.data import PocketData
from encoderlab.joint_models import JointPocketConditioner,pad_sequence_ids
from generatorlab.models import make_generator
from generatorlab.train_generator import sample_model, zdim


def shared_test_fingerprint(rows):
    import hashlib
    records=[]
    for i in range(len(rows["pdb_path"])):
        pdb=str(rows["pdb_path"][i]).replace("\\", "/")
        key=str(rows["key"][i]) if "key" in rows.files else pdb.split("/")[0]
        group=str(rows["group"][i])
        records.append((pdb,key,group))
    payload="\n".join("\t".join(x) for x in sorted(records))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_ddc(root,version):
    sys.path.insert(0,str(root.resolve()))
    from ddc_pub import ddc_v3 as ddc
    model_path=root/"ddc_pub"/f"{version}_pretrained"
    return ddc.DDC(model_name=str(model_path))


def decode_valid(lat,decoder,batch=256):
    out=[]
    for s in range(0,len(lat),batch):
        res=decoder.predict_batch(np.asarray(lat[s:s+batch],dtype=np.float32),temp=0)
        if res is None:continue
        smiles,_=res
        for smi in smiles:
            if isinstance(smi,str) and 20<len(smi)<120 and Chem.MolFromSmiles(smi) is not None:out.append(smi)
    return out


def main():
    ap=argparse.ArgumentParser(description="Official-protocol sampling for baseline, fixed-E0 generator arms, or final cross model.")
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cross-checkpoint",type=Path)
    src.add_argument("--encoder-checkpoint",type=Path,help="B0/E0 baseline or E0/E1-E8 encoder checkpoint")
    ap.add_argument("--generator",choices=["b0","g1","g2","g3","g4","g5","g6"],default="b0")
    ap.add_argument("--generator-checkpoint",type=Path,default=None)
    ap.add_argument("--data",type=Path,required=True);ap.add_argument("--graph-root",type=Path,required=True)
    ap.add_argument("--ddc-root",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--ddc-version",choices=["chembl","moses"],default="chembl")
    ap.add_argument("--batch-attempts",type=int,default=25600);ap.add_argument("--target-valid",type=int,default=100)
    ap.add_argument("--decode-batch",type=int,default=256);ap.add_argument("--max-rounds",type=int,default=0)
    ap.add_argument("--sampling-steps",type=int,default=0,help="Optional DDPM/Flow sampling steps; 0 uses each model's configured default.")
    ap.add_argument("--seed",type=int,default=0);ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=ap.parse_args()
    if args.batch_attempts<1 or args.target_valid<1:ap.error("batch-attempts and target-valid must be positive")
    if args.cross_checkpoint:
        ck=torch.load(args.cross_checkpoint,map_location="cpu",weights_only=False)
        if ck.get("format")!="pamol-cross-e2e-v1":raise ValueError("Invalid cross checkpoint")
        if ck.get("config",{}).get("molecule_representation","ddc")!="ddc":
            raise ValueError("Final SMILES/QVina evaluation currently requires the DDC representation branch")
        enc_name=ck["encoder"];gen_name=ck["generator"]
        cfg=ck.get("config",{})
        if cfg.get("coordinate_subset") != "coord_ok_true":
            raise ValueError("Cross checkpoint was not trained on the shared coord_ok=True subset")
        encoder_id=cfg.get("encoder_id") or ("E0" if enc_name=="e0" else ck.get("arm",enc_name.upper()))
        generator_id=cfg.get("generator_id") or ("B0" if gen_name=="b0" else gen_name.upper())
        conditioner=JointPocketConditioner(enc_name,freeze_plm=bool(cfg.get("freeze_plm",False)),
                                           use_lora=bool(cfg.get("lora",False))).to(args.device)
        conditioner.load_state_dict(ck["conditioner"],strict=True)
        if gen_name=="b0":generator=PaperGenerator().to(args.device)
        else:generator=make_generator(gen_name,ck.get("generator_cond_kind") or "concat",cond_dim=512).to(args.device)
        generator.load_state_dict(ck["generator_state"],strict=True)
        checkpoint_path=args.cross_checkpoint
    else:
        ck=torch.load(args.encoder_checkpoint,map_location="cpu",weights_only=False)
        if ck.get("config",{}).get("molecule_representation","ddc")!="ddc":
            raise ValueError("Final SMILES/QVina evaluation currently requires the DDC representation branch")
        if ck.get("format")=="pamol-paper-method-baseline-v3":enc_name="e0";encoder_id="E0";cond_state=ck["conditioner"];base_gen=ck["generator"]
        if ck.get("format")=="pamol-paper-method-baseline-v3" and ck.get("config",{}).get("molecule_representation")!="ddc":
            raise ValueError("Cross-combination final SMILES evaluation currently requires the DDC representation branch")
        elif ck.get("format")=="pamol-encoder-e2e-v1":enc_name=ck["name"];encoder_id=ck.get("arm",enc_name.upper());cond_state=ck["conditioner"];base_gen=ck["generator"]
        else:raise ValueError("Invalid encoder/baseline checkpoint")
        if ck.get("config",{}).get("coordinate_subset") != "coord_ok_true":
            raise ValueError("Encoder/baseline checkpoint was not trained on the shared coord_ok=True subset")
        conditioner=JointPocketConditioner(enc_name,freeze_plm=bool(ck.get("config",{}).get("freeze_plm",False)),
                                           use_lora=bool(ck.get("config",{}).get("lora",False))).to(args.device)
        conditioner.load_state_dict(cond_state,strict=True)
        if args.generator=="b0":
            if args.generator_checkpoint is not None:raise ValueError("B0 generator is stored in the encoder/baseline checkpoint")
            generator=PaperGenerator().to(args.device);generator.load_state_dict(base_gen,strict=True)
        else:
            if args.generator_checkpoint is None:ap.error("--generator-checkpoint required for G1-G6")
            gck=torch.load(args.generator_checkpoint,map_location="cpu",weights_only=False)
            if gck.get("format")!="pamol-generator-e2e-v1" or gck.get("name")!=args.generator:raise ValueError("Generator checkpoint mismatch")
            if gck.get("config",{}).get("train_row_hash") != ck.get("train_row_hash"):
                raise ValueError("Encoder and generator checkpoints use different train rows_v2")
            if gck.get("config",{}).get("coordinate_subset") != "coord_ok_true":
                raise ValueError("Generator checkpoint was not trained on the shared coord_ok=True subset")
            generator=make_generator(args.generator,gck["cond_kind"],cond_dim=512).to(args.device)
            generator.load_state_dict(gck.get("ema",gck["model"]),strict=True)
        gen_name=args.generator;generator_id="B0" if gen_name=="b0" else gen_name.upper();checkpoint_path=args.encoder_checkpoint
    conditioner.eval();generator.eval()
    data=PocketData(args.data,args.graph_root,load_test=True)
    expected_hash=ck.get("train_row_hash")
    if expected_hash is not None and expected_hash!=data.train_row_hash:
        raise ValueError("Checkpoint and rows_v2 differ")
    test_batch=data.test_graph_batch(device=args.device)
    decoder=load_ddc(args.ddc_root,args.ddc_version)
    proteins_dir=args.out/"proteins";proteins_dir.mkdir(parents=True,exist_ok=True)
    manifest={"split":"test","cond_mode":"correct","encoder":enc_name,"generator":gen_name,
              "checkpoint":str(checkpoint_path.resolve()),"batch_attempts":args.batch_attempts,
              "target_valid":args.target_valid,"seed":args.seed,"ddc_version":args.ddc_version,
              "noise_dim":zdim(generator),"sampling_steps":args.sampling_steps or None,
              "sampling_api":"model.sample for G4-G6; forward for B0/G1-G3","targets":[]}
    t_all=time.time()
    for i in range(len(data.te["latent"])):
        b={k:(v[i:i+1] if torch.is_tensor(v) and v.ndim>0 and v.shape[0]==len(data.te["latent"]) else v)
           for k,v in test_batch.items()}
        if enc_name in ("bilstm","transformer","esm2","prott5"):
            seqs=[data.test_seq[i]];ids,mask=pad_sequence_ids(seqs);ids=ids.to(args.device);mask=mask.to(args.device)
        else:seqs=ids=mask=None
        with torch.no_grad():condition=conditioner(b,seqs=seqs,ids=ids,mask=mask)
        pdb=str(data.te["pdb_path"][i]).replace("\\","/");stem=Path(pdb).with_suffix("")
        valid=[];attempts=0;rounds=0;t0=time.time()
        while len(valid)<args.target_valid:
            if args.max_rounds and rounds>=args.max_rounds:raise RuntimeError(f"max-rounds reached for {pdb}; valid={len(valid)}")
            rounds+=1;zgen=torch.Generator(device=args.device).manual_seed(args.seed*1000003+i*1009+rounds)
            noise_dim=zdim(generator)
            z=torch.randn(args.batch_attempts,noise_dim,device=args.device,generator=zgen)
            c=condition.repeat(args.batch_attempts,1)
            sample_steps=args.sampling_steps if args.sampling_steps>0 else None
            with torch.no_grad():latent=sample_model(generator,z,c,steps=sample_steps).float().cpu().numpy()
            valid.extend(decode_valid(latent,decoder,args.decode_batch));attempts+=args.batch_attempts
            print(f"[{i+1}/{len(data.te['latent'])}] {pdb}: attempts={attempts}, valid={len(valid)}",flush=True)
        target=proteins_dir/f"{stem}.latent";target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(valid,ensure_ascii=False),encoding="utf-8")
        manifest["targets"].append({"row":i,"pdb_path":pdb,"output":str(target),"attempts":attempts,
                                    "rounds":rounds,"valid_decoded":len(valid),"seconds":time.time()-t0,
                                    "coord_ok":bool(data.test_coord_ok[i]) if hasattr(data,"test_coord_ok") else None})
    manifest["total_seconds"]=time.time()-t_all
    manifest["mean_seconds_per_target"]=float(np.mean([x["seconds"] for x in manifest["targets"]]))
    args.out.mkdir(parents=True,exist_ok=True);(args.out/"sampling_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    meta={"split":"test","cond_mode":"correct","encoder":encoder_id,
          "generator":generator_id,"checkpoint":str(checkpoint_path.resolve()),"seed":args.seed,
          "attempts_per_row":None,"n_rows":len(manifest["targets"]),
          "coordinate_subset":"all_test_rows","pocket_fingerprint":shared_test_fingerprint(data.te),
          "train_row_hash":data.train_row_hash,
          "n_coord_ok":int(data.test_coord_ok.sum()),"n_coord_fallback":int((~data.test_coord_ok).sum())}
    (args.out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps({k:v for k,v in manifest.items() if k!="targets"},indent=2))

if __name__=="__main__":main()

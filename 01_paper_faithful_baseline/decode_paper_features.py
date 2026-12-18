from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from pamol_baseline.molecule_decoding import load_paper_decoder_checkpoint, decode_latent_batch


def main():
    ap=argparse.ArgumentParser(description="Decode generated 512-d paper Morgan+physchem F_m vectors with the supplementary trained SMILES decoder.")
    ap.add_argument("--decoder-checkpoint",type=Path,required=True)
    ap.add_argument("--input",type=Path,required=True,help="NPY array [N,512] of generated F_m vectors")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--batch-size",type=int,default=256)
    ap.add_argument("--max-length",type=int,default=160)
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=ap.parse_args()
    vectors=np.asarray(np.load(args.input),dtype=np.float32)
    if vectors.ndim!=2 or vectors.shape[1]!=512 or not np.isfinite(vectors).all():
        raise ValueError(f"Expected finite [N,512] feature vectors, got {vectors.shape}")
    _,decoder,vocab,ck=load_paper_decoder_checkpoint(args.decoder_checkpoint,args.device)
    decoded=[]
    for start in range(0,len(vectors),args.batch_size):
        batch=torch.as_tensor(vectors[start:start+args.batch_size],dtype=torch.float32,device=args.device)
        decoded.extend(decode_latent_batch(decoder,batch,vocab,max_length=args.max_length))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(decoded,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"n_features":len(vectors),"n_valid_smiles":sum(x is not None for x in decoded),
                      "valid_rate":sum(x is not None for x in decoded)/max(1,len(decoded)),
                      "decoder_checkpoint":str(args.decoder_checkpoint.resolve()),
                      "decoder_provenance":ck.get("source"),"out":str(args.out)},indent=2))

if __name__=="__main__":main()

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from pamol_baseline.molecule_representations.paper_morgan_physchem import (
    PaperMoleculeFeatureConfig, encode_smiles,
)


def main():
    ap=argparse.ArgumentParser(description="Encode molecules using the paper-described Morgan + five physicochemical features.")
    ap.add_argument("--csv",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--smiles-column",default="smiles");ap.add_argument("--radius",type=int,default=2)
    ap.add_argument("--n-bits",type=int,default=2048);ap.add_argument("--include-chirality",action="store_true")
    args=ap.parse_args();df=pd.read_csv(args.csv)
    if args.smiles_column not in df:raise KeyError(f"Missing SMILES column {args.smiles_column!r}")
    cfg=PaperMoleculeFeatureConfig(radius=args.radius,n_bits=args.n_bits,include_chirality=args.include_chirality)
    feats=encode_smiles(df[args.smiles_column].astype(str).tolist(),cfg)
    args.out.parent.mkdir(parents=True,exist_ok=True);np.save(args.out,feats)
    meta={"source_csv":str(args.csv.resolve()),"rows":len(df),"shape":list(feats.shape),
          "representation":"Morgan fingerprint concatenated with LogP,TPSA,MW,HBA,HBD",
          "config":cfg.to_dict(),"raw_feature_dim":int(feats.shape[1]),
          "512d_projection":"two-layer MLP input->1024->512 with ReLU; exact hidden width is an explicit engineering choice because paper only specifies MLP",
          "paper_unspecified":"Morgan radius/bit length and exact 512-d projection are not specified in the paper; defaults are explicit engineering choices"}
    args.out.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,indent=2))
if __name__=="__main__":main()

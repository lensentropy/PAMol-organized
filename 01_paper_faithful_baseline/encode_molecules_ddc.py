from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from pamol_baseline.molecule_representations.ddc_latent import encode_smiles_with_ddc

def main():
    ap=argparse.ArgumentParser(description="Encode molecules using the public GitHub ChEMBL DDC 512-d latent representation.")
    ap.add_argument("--csv",type=Path,required=True);ap.add_argument("--ddc-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--smiles-column",default="smiles")
    ap.add_argument("--model-version",choices=["chembl","moses"],default="chembl")
    args=ap.parse_args();df=pd.read_csv(args.csv)
    if args.smiles_column not in df:raise KeyError(f"Missing SMILES column {args.smiles_column!r}")
    z=encode_smiles_with_ddc(df[args.smiles_column].astype(str).tolist(),args.ddc_root,args.model_version)
    args.out.parent.mkdir(parents=True,exist_ok=True);np.save(args.out,z)
    meta={"source_csv":str(args.csv.resolve()),"rows":len(df),"shape":list(z.shape),
          "representation":"raw ChEMBL DDC latent; public GitHub implementation branch",
          "ddc_model":args.model_version,"normalization":"none"}
    args.out.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n");print(json.dumps(meta,indent=2))
if __name__=="__main__":main()

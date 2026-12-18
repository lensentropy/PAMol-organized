from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser(description="Decode a JSON/NPY 512-d latent array with the official DDC decoder.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--ddc-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ddc-version", choices=["chembl", "moses"], default="chembl")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.0)
    args = ap.parse_args()
    sys.path.insert(0, str(args.ddc_root.resolve()))
    from ddc_pub import ddc_v3 as ddc
    model_path = args.ddc_root / "ddc_pub" / f"{args.ddc_version}_pretrained"
    model = ddc.DDC(model_name=str(model_path))
    if args.input.suffix.lower() == ".npy":
        latent = np.load(args.input)
    else:
        latent = np.asarray(json.loads(args.input.read_text()), dtype=np.float32)
    latent = latent.reshape(-1, 512)
    out = []
    for start in range(0, len(latent), args.batch_size):
        res = model.predict_batch(latent[start:start + args.batch_size], temp=args.temp)
        if res is None:
            out.extend([None] * min(args.batch_size, len(latent) - start)); continue
        smiles, _ = res
        for smi in smiles:
            out.append(smi if isinstance(smi, str) and Chem.MolFromSmiles(smi) is not None else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"n_latents": len(latent), "n_decoded_valid": sum(s is not None for s in out), "out": str(args.out)}))

if __name__ == "__main__": main()

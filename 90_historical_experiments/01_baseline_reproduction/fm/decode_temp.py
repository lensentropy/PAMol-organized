"""Decode the same latents at several decoder temperatures.

The project always decoded with temp=0.0 (greedy). DDC's own default is temp=1, and the paper's
evaluate.py calls the same API. Greedy decoding on a frozen heteroencoder can flatten the output
distribution, which would show up exactly as our symptom: faithful chemistry but lower QED than
the reference model. This measures validity/QED/HA per temperature before anything is changed.

    python decode_temp.py --pool pools/main_g27 --n 470
"""
import argparse
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from ddc_pub import ddc_v3 as ddc  # noqa: E402

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
BS = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n", type=int, default=470)
    ap.add_argument("--temps", default="0.0,0.3,0.6,1.0")
    args = ap.parse_args()

    lat = np.load(args.pool + "/latents.npy").astype(np.float32)[: args.n]
    model = ddc.DDC(model_name=MODEL)

    out = {}
    for temp in [float(t) for t in args.temps.split(",")]:
        smis = []
        for i in range(0, len(lat), BS):
            ch = lat[i:i + BS]
            if len(ch) < BS:
                ch = np.concatenate([ch, np.repeat(ch[-1:], BS - len(ch), 0)], 0)
            got = model.predict_batch(ch, temp=temp)
            got = got[0] if got is not None else [None] * BS
            smis.extend(got[: min(BS, len(lat) - i)])
        mols = [Chem.MolFromSmiles(s) if s else None for s in smis]
        val = [m for m in mols if m is not None]
        canon = [Chem.MolToSmiles(m) for m in val]
        out[str(temp)] = {
            "validity": round(len(val) / len(smis), 4),
            "unique_ratio": round(len(set(canon)) / max(len(smis), 1), 4),
            "qed": round(float(np.mean([QED.qed(m) for m in val])), 4) if val else 0,
            "ha_median": float(np.median([m.GetNumHeavyAtoms() for m in val])) if val else 0,
        }
        print(json.dumps({temp: out[str(temp)]}), flush=True)
    json.dump(out, open(args.pool + "/decode_temp.json", "w"), indent=1)


if __name__ == "__main__":
    main()

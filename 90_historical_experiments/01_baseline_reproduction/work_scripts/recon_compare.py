"""Decode recon_check latents and compare with the reference ligands."""
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED

RDLogger.DisableLog("rdApp.*")
REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

D = "/root/autodl-tmp/work/recon_check"
model = ddc.DDC(model_name="/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained")
lat = np.load(f"{D}/latents.npy")[:, None, :].astype(np.float32)
meta = json.load(open(f"{D}/refs.json"))
refs = meta["refs"]

out = []
for i in range(0, len(lat), 256):
    chunk = lat[i:i + 256]
    if len(chunk) < 256:
        pad = np.repeat(chunk[-1:], 256 - len(chunk), axis=0)
        got, _ = model.predict_batch(np.concatenate([chunk, pad], axis=0), temp=0.0)
        out.extend(got[:len(lat) - i])
    else:
        got, _ = model.predict_batch(chunk, temp=0.0)
        out.extend(got)

fp = lambda s: (lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m else None)(
    Chem.MolFromSmiles(s) if s else None)

rows = []
for smi, ref in zip(out, refs):
    rm = Chem.MolFromSmiles(ref)
    gm = Chem.MolFromSmiles(smi) if smi else None
    if rm is None:
        continue
    rows.append({
        "valid": gm is not None,
        "exact": gm is not None and Chem.MolToSmiles(gm) == Chem.MolToSmiles(rm),
        "tanimoto": (DataStructs.TanimotoSimilarity(fp(smi), fp(ref))
                     if gm is not None and fp(ref) is not None else 0.0),
        "qed_gen": QED.qed(gm) if gm is not None else None,
        "qed_ref": QED.qed(rm),
        "logp_gen": Descriptors.MolLogP(gm) if gm is not None else None,
        "logp_ref": Descriptors.MolLogP(rm),
        "ha_gen": gm.GetNumHeavyAtoms() if gm is not None else None,
        "ha_ref": rm.GetNumHeavyAtoms(),
    })

import numpy as np
valid = [r for r in rows if r["valid"]]
res = {
    "n": len(rows),
    "validity": round(float(np.mean([r["valid"] for r in rows])), 4),
    "exact": round(float(np.mean([r["exact"] for r in rows])), 4),
    "tanimoto_mean": round(float(np.mean([r["tanimoto"] for r in rows])), 4),
    "qed_gen": round(float(np.mean([r["qed_gen"] for r in valid])), 4),
    "qed_ref": round(float(np.mean([r["qed_ref"] for r in rows])), 4),
    "logp_gen": round(float(np.mean([r["logp_gen"] for r in valid])), 3),
    "logp_ref": round(float(np.mean([r["logp_ref"] for r in rows])), 3),
    "ha_gen_median": float(np.median([r["ha_gen"] for r in valid])),
    "ha_ref_median": float(np.median([r["ha_ref"] for r in rows])),
}
print(json.dumps(res, indent=1))
json.dump(res, open(f"{D}/compare.json", "w"), indent=1)

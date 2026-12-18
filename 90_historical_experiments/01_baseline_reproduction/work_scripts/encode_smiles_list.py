"""Encode a list of SMILES with the official DDC (TF env) -> latents.npy."""
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
inp = sys.argv[1]
outp = sys.argv[2]
smiles = json.load(open(inp))
model = ddc.DDC(model_name=MODEL)
lat = []
for i in range(0, len(smiles), 512):
    chunk = smiles[i:i + 512]
    mols = []
    for s in chunk:
        m = Chem.MolFromSmiles(s)
        mols.append(Chem.Mol.ToBinary(m) if m is not None else Chem.Mol.ToBinary(Chem.MolFromSmiles("C")))
    lat.append(np.asarray(model.transform(model.vectorize(mols)), dtype=np.float32))
lat = np.concatenate(lat, 0).reshape(-1, 512)
np.save(outp, lat)
print("encoded", lat.shape, "->", outp)

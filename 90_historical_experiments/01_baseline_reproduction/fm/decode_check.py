"""Sanity check the frozen decoder + the latent/CSV alignment (run in the TF env)."""
import csv
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from ddc_pub import ddc_v3 as ddc  # noqa: E402

LAT = "/root/autodl-tmp/pamol_run_now/features/ddc_chembl_train_512.npy"
STAGING = "/root/autodl-tmp/pamol_run_now/audit/staging_train.csv"
MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
model = ddc.DDC(model_name=MODEL)
X = np.load(LAT, mmap_mode="r")[:N].astype(np.float32)
pad = np.repeat(X[-1:], 256 - len(X), axis=0)
got, _ = model.predict_batch(np.concatenate([X, pad]), temp=0.0)
got = got[:N]

rows = list(csv.DictReader(open(STAGING)))[:N]
same = 0
for i, (s, ref) in enumerate(zip(got, rows)):
    a = Chem.MolFromSmiles(s) if s else None
    b = Chem.MolFromSmiles(ref["smiles"])
    ca = Chem.MolToSmiles(a) if a else None
    cb = Chem.MolToSmiles(b) if b else None
    same += (ca == cb)
    q = QED.qed(a) if a else -1
    print(f"{i:2d} exact={ca == cb} qed={q:.2f} "
          f"ha={a.GetNumHeavyAtoms() if a else -1:3d} out={ca[:56] if ca else None}")
print(f"\nexact reconstruction {same}/{N}")

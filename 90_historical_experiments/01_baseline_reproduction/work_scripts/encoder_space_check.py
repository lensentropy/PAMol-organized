"""Is the pipeline's cached latent bank the same space as the official DDC?

Encodes the first N rows of the official train CSV with the official encoder and compares them
with the cached bank rows at the same indices. High cosine => same space (bank fine, something
else is wrong); low cosine => the bank was produced by a different encoder and the whole
downstream GAN was trained in the wrong latent space.
"""
import csv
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

OFFICIAL_ZIP = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
CACHED = "/root/autodl-tmp/pamol_run_now/features/ddc_chembl_train_512.npy"
N = 1024

model = ddc.DDC(model_name=OFFICIAL_ZIP)
mols = []
smiles = []
for i, r in enumerate(csv.DictReader(open(f"{REPO}/data/final_filtered_train.csv"))):
    if i >= N:
        break
    m = Chem.MolFromSmiles(r["smiles"])
    mols.append(Chem.Mol.ToBinary(m))
    smiles.append(r["smiles"])

lat = np.asarray(model.transform(model.vectorize(mols))).reshape(len(mols), -1)
bank = np.asarray(np.load(CACHED, mmap_mode="r")[:N], dtype=np.float32)
print("official latents", lat.shape, "cached", bank.shape, flush=True)

def cos(a, b):
    na = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    nb = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return (na * nb).sum(1)

same = cos(lat, bank)
print(f"cosine(official_row_i, cached_row_i): mean {same.mean():.4f} "
      f"median {np.median(same):.4f} min {same.min():.4f} max {same.max():.4f}", flush=True)

# also compare against a shuffled pairing to estimate the chance level
shuffled = cos(lat, bank[np.random.default_rng(0).permutation(N)])
print(f"cosine vs shuffled rows: mean {shuffled.mean():.4f}", flush=True)

print(f"norm official mean {np.linalg.norm(lat, axis=1).mean():.3f}; "
      f"cached mean {np.linalg.norm(bank, axis=1).mean():.3f}", flush=True)

json.dump(dict(cos_mean=float(same.mean()), cos_median=float(np.median(same)),
               cos_shuffled_mean=float(shuffled.mean()),
               norm_official=float(np.linalg.norm(lat, axis=1).mean()),
               norm_cached=float(np.linalg.norm(bank, axis=1).mean())),
          open("/root/autodl-tmp/work/encoder_space_check.json", "w"), indent=1)
print("wrote encoder_space_check.json")

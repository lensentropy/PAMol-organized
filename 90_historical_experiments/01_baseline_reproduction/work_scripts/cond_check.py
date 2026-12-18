"""Resolve the contradiction: same c* file, z=0, but different property profiles?

Decode three sets of latents side by side with the same decoder:
  A. G(0, c*) for 256 RANDOM c* rows            (reproduce recon_check)
  B. the retrieval latents saved for the z=0 run
  C. G(0, c*) for the first 8 test conditions   (what retrieval actually used)
and print latent norm + QED/LogP so any pipeline difference is visible.
"""
import json
import os
from pathlib import Path
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED

RDLogger.DisableLog("rdApp.*")
REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
model = ddc.DDC(model_name=MODEL)


def decode_all(lat):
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
    return out


def score(name, lat, refs=None):
    lat = lat.reshape(len(lat), 512)
    smis = decode_all(lat[:, None, :].astype(np.float32))
    mols = [Chem.MolFromSmiles(s) for s in smis if s]
    mols = [m for m in mols if m is not None]
    rec = {"name": name, "n": len(lat), "valid": len(mols) / len(lat),
           "lat_norm_mean": float(np.linalg.norm(lat, axis=1).mean()),
           "lat_norm_sd": float(np.linalg.norm(lat, axis=1).std()),
           "qed": round(float(np.mean([QED.qed(m) for m in mols])), 4),
           "logp": round(float(np.mean([Descriptors.MolLogP(m) for m in mols])), 3),
           "unique": len({Chem.MolToSmiles(m) for m in mols})}
    print(rec, flush=True)
    return rec


out = {}
# B: saved retrieval latents (z=0 run)
lat_B = np.load("/root/autodl-tmp/work/testgen_z0/matched/latents.npy")
out["B_retrieval_z0"] = score("B_retrieval_z0", lat_B[:1024])
out["B_retrieval_z0_all"] = score("B_retrieval_z0_all", lat_B)

# A/C: recompute from c* with z=0 using the same torch path
import torch
from models.Generator import C_Generator  # noqa: E402

g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth").cuda().eval()
c_star = np.load("/root/autodl-tmp/work/inversion/c_star_train.npy", mmap_mode="r")
rng = np.random.default_rng(0)
idx = rng.choice(len(c_star), 256, replace=False)
with torch.no_grad():
    c = torch.from_numpy(np.asarray(c_star[idx], dtype=np.float32)).cuda()
    z = torch.zeros(len(idx), 512, device="cuda")
    latA = g.model(torch.cat([z, c], 1)).cpu().numpy()
out["A_random_cstar_z0"] = score("A_random_cstar_z0", latA)

conds = np.load("/root/autodl-tmp/work/testgen_retrieval/retrieval/conditions.npy")
with torch.no_grad():
    c = torch.from_numpy(conds[:8].reshape(-1, 512).astype(np.float32)).cuda()
    z = torch.zeros(len(c), 512, device="cuda")
    latC = g.model(torch.cat([z, c], 1)).cpu().numpy()
out["C_test_conditions_z0"] = score("C_test_conditions_z0", latC)

Path("/root/autodl-tmp/work/cond_check.json").write_text(json.dumps(out, indent=1))

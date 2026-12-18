"""Decode the per-pocket latent files built for the surrogate training set (TF env)."""
import glob
import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np

REPO = "/root/autodl-tmp/work/official/PAMol"
import sys

sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

model = ddc.DDC(model_name="/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained")
root = Path("/root/autodl-tmp/work/surrogate")
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    latf = d / "latents.npy"
    if not latf.exists():
        continue
    lat = np.load(latf)
    if lat.ndim == 2:
        lat = lat[:, None, :]
    lat = lat.astype(np.float32)
    smis = []
    for i in range(0, len(lat), 256):
        chunk = lat[i:i + 256]
        if len(chunk) < 256:
            pad = np.repeat(chunk[-1:], 256 - len(chunk), axis=0)
            got, _ = model.predict_batch(np.concatenate([chunk, pad], axis=0), temp=0.0)
            smis.extend(got[:len(lat) - i])
        else:
            got, _ = model.predict_batch(chunk, temp=0.0)
            smis.extend(got)
    (d / "smiles.json").write_text(json.dumps(smis))
    print(d.name, len(smis), "decoded", flush=True)
print("done")

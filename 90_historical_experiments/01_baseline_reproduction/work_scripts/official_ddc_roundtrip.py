"""Official-DDC round trip: encode then decode real CrossDocked ligands, measure reconstruction.

Decides whether the ~66% reconstruction ceiling measured on the pipeline's decoder is a property
of the data or a defect of the previous reimplementation.

Compares three decoders on the same 1024 official-train ligands (stratified by heavy-atom count):
  A. official 2019 ChEMBL DDC zip (CuDNN LSTM, needs GPU)
  B. pipeline CPU-rebuilt zip (plain LSTM, CPU)
and additionally decodes the pipeline's cached latents (ddc_chembl_train_512.npy) to check
whether its *encoder* agrees with the official one.
"""
import csv
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else "0"

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from ddc_pub import ddc_v3 as ddc  # noqa: E402

TRAIN = f"{REPO}/data/final_filtered_train.csv"
OFFICIAL_ZIP = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
CPU_ZIP = "/root/autodl-tmp/pamol_run_now/models/chembl_pretrained_cpu"
CACHED = "/root/autodl-tmp/pamol_run_now/features/ddc_chembl_train_512.npy"
OUT = "/root/autodl-tmp/work/official_ddc_roundtrip.json"


def ha(smiles):
    m = Chem.MolFromSmiles(smiles)
    return m.GetNumHeavyAtoms() if m else None


rows = [r for r in csv.DictReader(open(TRAIN)) if ha(r["smiles"])]
# stratified sample across the size range, 128 per bracket
brackets = [(15, 19), (20, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49), (50, 75)]
rng = np.random.default_rng(0)
sample = []
for lo, hi in brackets:
    pool = [r for r in rows if lo <= ha(r["smiles"]) <= hi]
    if not pool:
        continue
    take = rng.choice(len(pool), size=min(128, len(pool)), replace=False)
    sample.extend(pool[i] for i in take)
print(f"sample: {len(sample)} ligands across {len(brackets)} size brackets", flush=True)

mols = []
keep = []
for r in sample:
    m = Chem.MolFromSmiles(r["smiles"])
    try:
        mols.append(Chem.Mol.ToBinary(m))
        keep.append(r)
    except Exception:
        pass
print(f"binarised: {len(mols)}", flush=True)


def decode_all(model, latents):
    out = []
    n = len(latents)
    i = 0
    while i < n:
        chunk = latents[i:i + 256]
        if len(chunk) < 256:  # decode.py relies on full batches; pad by repeat
            pad = np.repeat(chunk[-1:], 256 - len(chunk), axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
            got, _ = model.predict_batch(chunk, temp=0.0)
            out.extend(got[:len(latents) - i])
        else:
            got, _ = model.predict_batch(chunk, temp=0.0)
            out.extend(got)
        i += 256
    return out[:n]


def score(decoded, refs):
    bins = {}
    for smi, ref in zip(decoded, refs):
        ref_mol = Chem.MolFromSmiles(ref)
        if ref_mol is None:
            continue
        target = Chem.MolToSmiles(ref_mol)
        k = ref_mol.GetNumHeavyAtoms()
        b = bins.setdefault(k_range(k), [0, 0, 0])
        b[0] += 1
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is not None:
            b[1] += 1
            if Chem.MolToSmiles(m) == target:
                b[2] += 1
    return bins


def k_range(k):
    for lo, hi in brackets:
        if lo <= k <= hi:
            return f"{lo}-{hi}"
    return "other"


results = {}
for label, path in (("official_chembl", OFFICIAL_ZIP), ("pipeline_cpu", CPU_ZIP)):
    try:
        print(f"loading {label}: {path}.zip", flush=True)
        model = ddc.DDC(model_name=path)
        lat = model.transform(model.vectorize(mols))
        print(f"  encoded -> {lat.shape}", flush=True)
        decoded = decode_all(model, np.asarray(lat))
        results[label] = score(decoded, [r["smiles"] for r in keep])
        print(f"  {label} done", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  {label} FAILED: {type(exc).__name__}: {exc}", flush=True)
        results[label] = {"error": f"{type(exc).__name__}: {exc}"}

# decode the pipeline's cached latents with whichever model loaded
if os.path.exists(CACHED):
    try:
        model = ddc.DDC(model_name=OFFICIAL_ZIP)
        bank = np.load(CACHED, mmap_mode="r")
        sub = np.asarray(bank[:1024], dtype=np.float32)[:, None, :]
        decoded = decode_all(model, sub)
        valid = sum(1 for s in decoded if s and Chem.MolFromSmiles(s) is not None)
        results["cached_latents_official_decoder"] = {
            "n": len(decoded), "valid": valid, "validity": valid / len(decoded)}
    except Exception as exc:  # noqa: BLE001
        results["cached_latents_official_decoder"] = {"error": f"{type(exc).__name__}: {exc}"}

print()
for label, table in results.items():
    if not isinstance(table, dict) or "error" in table:
        print(f"{label}: {table}")
        continue
    if "validity" in table:
        print(f"{label}: valid {table['valid']}/{table['n']} = {table['validity']*100:.1f}%")
        continue
    print(f"== {label} ==")
    tn = tv = te = 0
    for b in [f"{lo}-{hi}" for lo, hi in brackets if f"{lo}-{hi}" in table]:
        n, v, e = table[b]
        tn += n
        tv += v
        te += e
        print(f"  {b:>7}  n={n:>4}  valid {v:>4} ({v/n*100:5.1f}%)  exact {e:>4} ({e/n*100:5.1f}%)")
    print(f"  {'ALL':>7}  n={tn:>4}  valid {tv:>4} ({tv/tn*100:5.1f}%)  exact {te:>4} ({te/tn*100:5.1f}%)")

json.dump({k: (v if isinstance(v, dict) else v) for k, v in results.items()}, open(OUT, "w"), indent=1)
print("wrote", OUT)

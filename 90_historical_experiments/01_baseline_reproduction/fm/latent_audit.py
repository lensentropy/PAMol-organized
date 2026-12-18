"""Audit the stored training latents: are they decodable, and which source rows are junk?

If a source SMILES cannot be represented by the DDC charset (or exceeds its max length),
its latent is meaningless - and a generative model trained on those rows learns noise.
"""
import csv
import os
import sys
from collections import Counter

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from ddc_pub import ddc_v3 as ddc  # noqa: E402

LAT = "/root/autodl-tmp/pamol_run_now/features/ddc_chembl_train_512.npy"
STAGING = "/root/autodl-tmp/pamol_run_now/audit/staging_train.csv"
MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300

model = ddc.DDC(model_name=MODEL)
charset = set(getattr(model, "charset", "") or "")
maxlen = int(getattr(model, "maxlen", 0) or 0)
print(f"charset size={len(charset)} maxlen={maxlen}")

rows = list(csv.DictReader(open(STAGING)))[:N]
X = np.load(LAT, mmap_mode="r")[:N].astype(np.float32)

# decode in chunks of 256 (model requires a fixed batch size)
got = []
for i in range(0, len(X), 256):
    chunk = X[i:i + 256]
    if len(chunk) < 256:
        chunk = np.concatenate([chunk, np.repeat(chunk[-1:], 256 - len(chunk), 0)])
    out, _ = model.predict_batch(chunk, temp=0.0)
    got.extend(out[: min(256, len(X) - i)])

stats = Counter()
bad_chars = Counter()
examples = []
for i, (smi, dec) in enumerate(zip([r["smiles"] for r in rows], got)):
    ref = Chem.MolFromSmiles(smi)
    out = Chem.MolFromSmiles(dec) if dec else None
    can_ref = Chem.MolToSmiles(ref) if ref else None
    can_out = Chem.MolToSmiles(out) if out else None
    oov = sorted({c for c in smi if c not in charset})
    too_long = maxlen and len(smi) > maxlen
    for c in oov:
        bad_chars[c] += 1
    stats["n"] += 1
    stats["invalid_src"] += ref is None
    stats["oov"] += bool(oov)
    stats["too_long"] += bool(too_long)
    stats["decode_invalid"] += can_out is None
    stats["exact"] += (can_ref is not None and can_ref == can_out)
    clean = (not oov) and (not too_long)
    stats["exact_clean"] += (clean and can_ref == can_out)
    stats["clean"] += clean
    if can_ref != can_out and len(examples) < 8:
        examples.append((i, smi[:70], (can_out or "INVALID")[:70], "".join(oov), too_long))

n = stats["n"]
print(f"\nrows={n}")
for k in ("invalid_src", "oov", "too_long", "decode_invalid", "exact", "clean", "exact_clean"):
    print(f"  {k:14s} {stats[k]:5d}  {stats[k]/n:6.1%}")
if stats["clean"]:
    print(f"  exact|clean    {stats['exact_clean']/stats['clean']:6.1%}  "
          f"(clean rows = {stats['clean']})")
if n > stats["clean"]:
    rest = n - stats["clean"]
    print(f"  exact|dirty    {(stats['exact'] - stats['exact_clean'])/rest:6.1%}  "
          f"(dirty rows = {rest})")
print("\noff-charset characters:", bad_chars.most_common(10))
print("\nexamples (idx, source, decoded, oov, too_long):")
for e in examples:
    print("  ", e)

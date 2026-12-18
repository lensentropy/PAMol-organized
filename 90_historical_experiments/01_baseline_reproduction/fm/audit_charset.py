"""How much of the stored training set is actually representable by the DDC charset?

A row whose SMILES uses a character outside the decoder charset cannot be encoded
faithfully, so its stored latent carries no usable structure. Measure how many such
rows there are and how their latents differ from the clean ones.
"""
import csv
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/work/official/PAMol")
from ddc_pub import ddc_v3 as ddc  # noqa: E402

LAT = "/root/autodl-tmp/pamol_run_now/features/ddc_chembl_train_512.npy"
STAGING = "/root/autodl-tmp/pamol_run_now/audit/staging_train.csv"
MODEL = "/root/autodl-tmp/pamol-work/PAMol-main/autoencoder/chembl_pretrained"

m = ddc.DDC(model_name=MODEL)
charset = m.charset
print("charset:", repr(charset), "size", len(charset))
print("maxlen:", m.maxlen)

rows = list(csv.DictReader(open(STAGING)))
smis = [r["smiles"] for r in rows]
n = len(smis)
cs = set(charset)
oov = np.zeros(n, bool)
which = {}
for i, s in enumerate(smis):
    bad = {c for c in s if c not in cs}
    if bad:
        oov[i] = True
        for c in bad:
            which[c] = which.get(c, 0) + 1
long = np.array([len(s) > m.maxlen for s in smis]) if m.maxlen else np.zeros(n, bool)
print(f"rows={n}  oov={oov.sum()} ({oov.mean():.1%})  too_long={long.sum()}")

X = np.load(LAT, mmap_mode="r")
norms = np.empty(n, np.float32)
for i in range(0, n, 20000):
    chunk = np.asarray(X[i:i + 20000], np.float32)
    norms[i:i + len(chunk)] = np.linalg.norm(chunk, axis=1)

def q(a, name):
    if len(a) == 0:
        print(f"  {name:8s} empty"); return
    ps = np.percentile(a, [1, 25, 50, 75, 99, 100])
    print(f"  {name:8s} n={len(a):6d} |x| p1={ps[0]:.1f} p25={ps[1]:.1f} "
          f"p50={ps[2]:.1f} p75={ps[3]:.1f} p99={ps[4]:.1f} max={ps[5]:.1f}")

print("\nlatent L2 norm by group:")
q(norms[~oov], "clean")
q(norms[oov], "oov")
print("\noff-charset characters:", sorted(which.items(), key=lambda kv: -kv[1])[:10])
print(f"\nusable rows: {(~oov).sum()} / {n} = {(~oov).mean():.1%}")
np.save("/root/autodl-tmp/work/fm/clean_mask.npy", ~oov)
print("mask saved -> /root/autodl-tmp/work/fm/clean_mask.npy")

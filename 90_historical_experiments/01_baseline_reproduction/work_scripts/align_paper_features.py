"""Align the paper-style features to the official 53,268 rows and check coverage.

Assets on the box:
  * TAPE ProteinBERT pooled sequence embeddings : proteinbert_train_768.npy (99,981 x 768)
  * pocket hypergraphs (node features + g)      : hgnn_graphs/train/NNNNNN.npz (99,940 files)
  * our official rows                            : adapter_data/train.npz (feat_row -> staging index)
"""
import json
import numpy as np
from pathlib import Path

W = Path("/root/autodl-tmp/work")
F = Path("/root/autodl-tmp/pamol_run_now/features")

ad = np.load(W / "adapter_data/train.npz")
feat_row = ad["feat_row"]
print(f"official rows {len(feat_row)} | feat_row range [{feat_row.min()}, {feat_row.max()}]")

tape = np.load(F / "proteinbert_train_768.npy", mmap_mode="r")
print(f"TAPE {tape.shape} dtype {tape.dtype}")
ok_tape = (feat_row >= 0) & (feat_row < tape.shape[0])
norms = np.linalg.norm(np.asarray(tape[feat_row[ok_tape][:200]]), axis=1)
print(f"  mapped {ok_tape.sum()}/{len(feat_row)} | tape norm mean {norms.mean():.2f} sd {norms.std():.2f}")

gdir = F / "hgnn_graphs/train"
idx = feat_row[ok_tape][:5]
for i in idx:
    p = gdir / f"{int(i):06d}.npz"
    if p.exists():
        d = np.load(p)
        print(f"  graph {p.name}: x {d['x'].shape} g {d['g'].shape} "
              f"| g nnz {int((d['g'] != 0).sum())} | x mean {d['x'].mean():.3f}")
    else:
        print(f"  graph {p.name}: MISSING")

# coverage of graphs across all mapped rows (sample 2000 to keep it quick)
sample = feat_row[ok_tape]
rng = np.random.default_rng(0)
sub = rng.choice(sample, size=min(2000, len(sample)), replace=False)
have = sum(1 for i in sub if (gdir / f"{int(i):06d}.npz").exists())
print(f"graph coverage (sample of {len(sub)}): {have}/{len(sub)}")

meta = json.load(open(W / "adapter_data/manifest.json"))
print("manifest join:", meta["join"])

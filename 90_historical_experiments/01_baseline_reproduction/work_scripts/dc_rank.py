"""Does the paper's conditional discriminator rank binding affinity?

For every docked molecule we have: its DDC latent (re-encoded), the condition used for its pocket,
the Vina score. Compute D_c([latent, condition]) and ask
  1. Spearman correlation with Vina (a usable reranker would show a clear relationship),
  2. what happens to the mean Vina / High Affinity if we keep only the top-k by D_c per pocket.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Discriminator import Discriminator  # noqa: E402

CK = f"{REPO}/storage/cross_dock/mol_cross"
D = Path("/root/autodl-tmp/work/docking")
scores = json.load(open(D / "gen_scores_qed.json"))
lat = np.load("/root/autodl-tmp/work/docking/smiles_latents.npy")
conds = np.load("/root/autodl-tmp/work/testgen_qed/matched/conditions.npy")  # (47, K, 512)

dc = Discriminator((1, 1024))
dc.model.load_state_dict(torch.load(f"{CK}/c_discriminator.pth", map_location="cpu")["model"])
dc = dc.cuda().eval()

rows = []
for i, r in enumerate(scores):
    if r["score"] is None or i >= len(lat):
        continue
    rows.append((r["row"], float(r["score"]), i))

by_pocket = {}
for row, sc, idx in rows:
    by_pocket.setdefault(row, []).append((sc, idx))

out = {}
all_scores, all_dc = [], []
for row, items in by_pocket.items():
    c = torch.from_numpy(conds[row].mean(0)).cuda().view(1, 512)
    idxs = [i for _, i in items]
    x = torch.from_numpy(lat[idxs]).cuda()
    with torch.no_grad():
        s = dc(torch.cat([x, c.repeat(len(x), 1)], 1)).squeeze(1).cpu().numpy()
    all_scores.extend([sc for sc, _ in items])
    all_dc.extend(s.tolist())
    out[row] = {"vina": [sc for sc, _ in items], "dc": s.tolist()}

all_scores = np.array(all_scores)
all_dc = np.array(all_dc)
rho, p = spearmanr(all_dc, all_scores)
print(f"pooled Spearman(D_c, Vina) = {rho:.4f} (p={p:.2e}, n={len(all_scores)})")

# per-pocket correlation sign consistency
signs = []
for row, v in out.items():
    if len(v["vina"]) >= 10:
        r, _ = spearmanr(v["dc"], v["vina"])
        if not np.isnan(r):
            signs.append(r)
print(f"per-pocket Spearman: mean {np.mean(signs):.3f}, positive in "
      f"{np.mean(np.array(signs) > 0) * 100:.0f}% of {len(signs)} pockets")

# selection simulation: keep top-k by D_c (higher = more 'real' under the critic)
def select_eval(k):
    kept_v, better = [], []
    for row, v in out.items():
        order = np.argsort(-np.array(v["dc"]))[:k]
        kept_v.extend(np.array(v["vina"])[order])
    return np.mean(kept_v), len(kept_v)

print("\nselection by D_c:")
for k in (5, 10, 20, 30):
    m, n = select_eval(k)
    print(f"  top-{k:>2}: mean Vina {m:.3f} over {n} molecules")
print(f"  all    : mean Vina {all_scores.mean():.3f} over {len(all_scores)} molecules")

(D / "dc_rank.json").write_text(json.dumps({"spearman": float(rho), "p": float(p),
                                            "per_pocket_mean": float(np.mean(signs))}, indent=1))

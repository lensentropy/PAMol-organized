"""Non-parametric condition sampler: borrow c* from the nearest training pockets.

Regression to the mean landed off the real-ligand manifold (QED 0.44 vs 0.486 for the true c*).
Here each test pocket instead borrows the inversion targets of its K nearest *distinct* training
pockets, so every condition is one that provably reproduces a real CrossDocked ligand.
Also reports within-pocket feature consistency (are pocket features really per-pocket?).
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

CK = f"{REPO}/storage/cross_dock/mol_cross"
AD = Path("/root/autodl-tmp/work/adapter_data")
INV = Path("/root/autodl-tmp/work/inversion")
REG = Path("/root/autodl-tmp/work/cond_regressor")
OUT = Path("/root/autodl-tmp/work/testgen_retrieval")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--per-cond", type=int, default=32)
    ap.add_argument("--z-sigma", type=float, default=1.0,
                    help="std of the latent noise z; z=0 reproduces the borrowed ligand, larger z "
                         "buys diversity at the cost of drifting off the ligand manifold")
    ap.add_argument("--min-qed", type=float, default=0.0,
                    help="only borrow conditions from training ligands with QED >= this")
    ap.add_argument("--min-rings", type=int, default=0,
                    help="only borrow conditions from training ligands with at least this many rings "
                         "(within-pocket Vina correlates with ring count at rho=-0.44)")
    ap.add_argument("--size-targets", default="",
                    help="JSON from size_targets.py: {targets: {row: {pred_ha}}}; restricts borrowed "
                         "ligands to the predicted size of that pocket")
    ap.add_argument("--size-tol", type=float, default=5.0)
    ap.add_argument("--logp-range", default="",
                    help="e.g. -0.4,5.6 : restrict borrowed ligands to this LogP window")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    ck = torch.load(REG / "regressor.pt", map_location="cpu")
    mu, sd = ck["mu"], ck["sd"]

    train = np.load(AD / "train.npz")
    test = np.load(AD / "test.npz")
    xtr = (train["pocket"].astype(np.float32) - mu) / sd
    xte = (test["pocket"].astype(np.float32) - mu) / sd
    c_star = np.load(INV / "c_star_train.npy", mmap_mode="r")

    rows = list(csv.DictReader(open("/root/autodl-tmp/work/official_space/train_rows.csv")))
    paths = [r["pdb_path"] for r in rows]
    # CrossDocked: one pocket holds many ligands, so the pocket identity is the directory
    keys = [p.split("/")[0] for p in paths]

    # diagnostic: are the same pocket's features identical across its ligands?
    by_pocket = {}
    for i, k in enumerate(keys):
        by_pocket.setdefault(k, []).append(i)
    dups = [v for v in by_pocket.values() if len(v) > 1][:200]
    within = []
    for v in dups:
        a = xtr[v[0]]
        for j in v[1:]:
            b = xtr[j]
            within.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    print(f"train pairs {len(paths)} | pockets {len(by_pocket)} | "
          f"within-pocket feature cosine mean {np.mean(within) if within else float('nan'):.4f} "
          f"(n={len(within)})", flush=True)

    xtr_n = xtr / (np.linalg.norm(xtr, axis=1, keepdims=True) + 1e-9)
    xte_n = xte / (np.linalg.norm(xte, axis=1, keepdims=True) + 1e-9)
    sim = xte_n @ xtr_n.T

    # optional property filter on the *borrowable* ligands
    allowed = np.ones(len(paths), dtype=bool)
    if args.min_qed > 0 or args.logp_range or args.min_rings > 0:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors, QED, rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")
        lo, hi = (-1e9, 1e9)
        if args.logp_range:
            a, b = args.logp_range.split(",")
            lo, hi = float(a), float(b)
        for k, (p, s) in enumerate(zip(paths, [r["smiles"] for r in rows])):
            m = Chem.MolFromSmiles(s)
            if m is None:
                allowed[k] = False
                continue
            if args.min_qed > 0 and QED.qed(m) < args.min_qed:
                allowed[k] = False
            if args.min_rings > 0 and rdMolDescriptors.CalcNumRings(m) < args.min_rings:
                allowed[k] = False
            if not (lo <= Descriptors.MolLogP(m) <= hi):
                allowed[k] = False
        print(f"property filter keeps {allowed.sum()}/{len(allowed)} training ligands "
              f"(min_qed={args.min_qed}, min_rings={args.min_rings}, logp={args.logp_range})", flush=True)

    conds, picked = [], []
    size_target = None
    if args.size_targets:
        st = json.loads(Path(args.size_targets).read_text())["targets"]
        size_target = np.array([st[str(i)]["pred_ha"] for i in range(len(xte))])
        from rdkit import Chem as _Chem, RDLogger as _RL
        _RL.DisableLog("rdApp.*")
        ha_tr = np.array([(_Chem.MolFromSmiles(r["smiles"]).GetNumHeavyAtoms()
                           if _Chem.MolFromSmiles(r["smiles"]) else 0) for r in rows])
        print(f"size targets loaded: mean {size_target.mean():.1f} HA, tol {args.size_tol}", flush=True)
    for i in range(len(xte)):
        order = np.argsort(-sim[i])
        seen, chosen = set(), []
        tols = ([args.size_tol, args.size_tol * 2, args.size_tol * 4, 1e9]
                if size_target is not None else [1e9])
        for tol in tols:
            for j in order:
                if not allowed[j] or keys[j] in seen:
                    continue
                if size_target is not None and abs(ha_tr[j] - size_target[i]) > tol:
                    continue
                seen.add(keys[j])
                chosen.append(j)
                if len(chosen) == args.k:
                    break
            if len(chosen) == args.k:
                break
        picked.append(chosen)
        conds.append(np.asarray(c_star[chosen], dtype=np.float32))
    conds = np.stack(conds)          # (47, K, 512)
    print(f"nearest-pocket similarity: mean top1 {sim.max(1).mean():.3f}", flush=True)

    g = C_Generator.load(f"{CK}/2000_generator.pth").to(device).eval()
    d = Path(args.out)
    d.mkdir(parents=True, exist_ok=True)
    lats, ids = [], []
    with torch.no_grad():
        for i in range(len(xte)):
            for c in conds[i]:
                ct = torch.from_numpy(c).to(device).view(1, 512).repeat(args.per_cond, 1)
                z = torch.randn(args.per_cond, 512, device=device) * args.z_sigma
                lats.append(g.model(torch.cat([z, ct], dim=1)).cpu().numpy())
                ids.append(np.full(args.per_cond, i, dtype=np.int32))
    np.save(d / "latents.npy", np.concatenate(lats).astype(np.float32))
    np.save(d / "pocket_index.npy", np.concatenate(ids))
    np.save(d / "conditions.npy", conds)
    print("saved", np.concatenate(lats).shape, "->", d, flush=True)


if __name__ == "__main__":
    main()

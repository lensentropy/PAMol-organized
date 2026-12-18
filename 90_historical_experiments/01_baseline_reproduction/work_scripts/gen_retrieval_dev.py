"""Dev-set estimate of the retrieval prior (the best-known pipeline), with zero test-set contact.

For every dev pocket: borrow the inversion targets c* of its K nearest *distinct* donor pockets, where
the donor pool excludes every dev pocket (so no dev ligand can donate to a dev pocket) and is
restricted to ligands that pass the QED/LogP screen used by the reported best configuration.
Generate with the released frozen generator at z=0, decode and dock on the dev receptors.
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

W = Path("/root/autodl-tmp/work")
AD = W / "adapter_data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--per-pocket", type=int, default=32)
    ap.add_argument("--min-qed", type=float, default=0.75)
    ap.add_argument("--logp-range", default="-0.4,5.6")
    ap.add_argument("--min-rings", type=int, default=0, help="donor ligands must have >= this many rings")
    ap.add_argument("--n-pockets", type=int, default=20)
    ap.add_argument("--out", default=str(W / "dev_eval/retrieval"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    ck = torch.load(W / "cond_regressor/regressor.pt", map_location="cpu")
    mu, sd = ck["mu"], ck["sd"]

    train = np.load(AD / "train.npz")
    xtr = (train["pocket"].astype(np.float32) - mu) / sd
    c_star = np.load(W / "inversion/c_star_train.npy", mmap_mode="r")
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    keys = np.array([r["pdb_path"].split("/")[0] for r in rows])

    split = json.load(open(W / "dev_split/dev_split.json"))
    dev_keys = set(split["dev_pockets"])
    idx = json.loads((W / "dev_docking/index.json").read_text())
    dev_rows = [int(r) for r in split["dev_rows"] if str(r) in idx][: args.n_pockets]
    print(f"dev pockets evaluated: {len(dev_rows)}", flush=True)

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    lo, hi = [float(x) for x in args.logp_range.split(",")]
    allowed = np.zeros(len(rows), dtype=bool)
    for k, r in enumerate(rows):
        if keys[k] in dev_keys:                     # never donate from the dev set
            continue
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        allowed[k] = (QED.qed(m) >= args.min_qed and lo <= Descriptors.MolLogP(m) <= hi
                      and rdMolDescriptors.CalcNumRings(m) >= args.min_rings)
    print(f"donor ligands passing the screen: {allowed.sum()}", flush=True)

    xtr_n = xtr / (np.linalg.norm(xtr, axis=1, keepdims=True) + 1e-9)
    xdev_n = xtr_n[dev_rows]
    sim = xdev_n @ xtr_n.T

    g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth").to(device).eval()
    lat, ids = [], []
    for a, i in enumerate(dev_rows):
        order = np.argsort(-sim[a])
        seen, chosen = set(), []
        for j in order:
            if not allowed[j] or keys[j] in seen:
                continue
            seen.add(keys[j])
            chosen.append(int(j))
            if len(chosen) == args.k:
                break
        cond = np.asarray(c_star[chosen], dtype=np.float32)
        pick = np.resize(cond, (args.per_pocket, 512))
        with torch.no_grad():
            z = torch.zeros(args.per_pocket, 512, device=device)
            out = g.model(torch.cat([z, torch.from_numpy(pick).to(device)], 1))
        lat.append(out.cpu().numpy())
        ids.append(np.full(args.per_pocket, i, dtype=np.int32))
        if (a + 1) % 5 == 0:
            print(f"{a+1}/{len(dev_rows)} | top1 sim {sim[a].max():.3f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", np.concatenate(lat).astype(np.float32))
    np.save(out / "pocket_index.npy", np.concatenate(ids))
    print("saved", np.concatenate(lat).shape, "->", out)


if __name__ == "__main__":
    main()

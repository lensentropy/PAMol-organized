"""Build docking labels on held-out TRAINING pockets for the V3 affinity surrogate.

Picks pockets from the official train split that are neither dev, nor structurally close to the test
set; generates candidates with the V3b retrieval prior; docks them with the local Vina protocol
(cheap label); keeps a disjoint pocket split for surrogate validation.
"""
import argparse
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")
REPO = W / "official/PAMol"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(W))
from models.Generator import C_Generator  # noqa: E402
from v3_cond_mog import MoGConditioner  # noqa: E402

ROOTS = [Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10"),
         Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
         Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]


def pick_pockets(n_train, n_val, seed=0):
    split = json.load(open(W / "dev_split/dev_split.json"))
    dev_set = set(split["dev_pockets"])
    excluded = set(split["excluded_similar"])
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    keys = [r["pdb_path"].split("/")[0] for r in rows]
    first = {}
    for i, k in enumerate(keys):
        if k in dev_set or k in excluded:
            continue
        first.setdefault(k, i)
    cand = sorted(first.items())
    rng = np.random.RandomState(seed)
    rng.shuffle(cand)
    take = cand[: n_train + n_val]
    return [(k, i) for k, i in take[:n_train]], [(k, i) for k, i in take[n_train:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pockets", type=int, default=28)
    ap.add_argument("--val-pockets", type=int, default=10)
    ap.add_argument("--per-pocket", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=str(W / "surrogate_v3"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    tr_p, va_p = pick_pockets(args.train_pockets, args.val_pockets)
    pockets = tr_p + va_p
    print(f"pockets: train {len(tr_p)} val {len(va_p)} | {args.per_pocket} candidates each", flush=True)

    ck = torch.load(W / "v3/mog40_best.pt", map_location="cpu")
    model = MoGConditioner(k=ck["k"]).to(device).eval()
    model.load_state_dict(ck["model"])
    cstar = np.load(W / "inversion/c_star_train.npy", mmap_mode="r")
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    keys = np.array([r["pdb_path"].split("/")[0] for r in rows])
    tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
    feat_row = np.load(W / "adapter_data/train.npz")["feat_row"]

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    allowed = np.array([i for i, r in enumerate(rows)
                        if (lambda m: m is not None and QED.qed(m) >= 0.75
                            and -0.4 <= Descriptors.MolLogP(m) <= 5.6)(Chem.MolFromSmiles(r["smiles"]))],
                       dtype=np.int64)
    print(f"allowed donors {len(allowed)}", flush=True)

    C = torch.from_numpy(np.asarray(cstar, dtype=np.float32)).to(device)
    g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth").to(device).eval()

    lat, ids = [], []
    with torch.no_grad():
        for n, (k, row) in enumerate(pockets):
            x = (np.asarray(tape[feat_row[row]], dtype=np.float32) - ck["xm"]) / ck["xs"]
            xt = torch.from_numpy(x[None]).to(device)
            logits, mu, logvar, _ = model(xt)
            logw = F.log_softmax(logits, -1)[0]
            mu, logvar = mu[0], logvar[0]
            var = torch.exp(logvar)
            best = torch.full((C.shape[0],), -1e9, device=device)
            for s in range(0, C.shape[0], 8192):
                chunk = C[s:s + 8192]
                comp = -0.5 * (((chunk.unsqueeze(0) - mu.unsqueeze(1)) ** 2) / var.unsqueeze(1)
                               + logvar.unsqueeze(1)).sum(-1)
                best[s:s + 8192] = torch.logsumexp(logw.unsqueeze(1) + comp, dim=0)
            mask = torch.zeros_like(best, dtype=torch.bool)
            mask[torch.from_numpy(allowed).to(device)] = True
            best = best.masked_fill(~mask, -1e9)
            order = torch.argsort(-best)
            seen, chosen = set(), []
            for j in order.tolist():
                if best[j] < -1e8 or keys[j] in seen:
                    continue
                seen.add(keys[j])
                chosen.append(j)
                if len(chosen) == args.per_pocket:
                    break
            cond = np.asarray(cstar[chosen], dtype=np.float32)
            z = torch.zeros(len(cond), 512, device=device)
            lat.append(g.model(torch.cat([z, torch.from_numpy(cond).to(device)], 1)).cpu().numpy())
            ids.append(np.full(len(cond), n, dtype=np.int32))
            if (n + 1) % 10 == 0:
                print(f"generated {n+1}/{len(pockets)}", flush=True)

    np.save(out / "latents.npy", np.concatenate(lat).astype(np.float32))
    np.save(out / "pocket_index.npy", np.concatenate(ids))
    meta = {"pockets": [{"key": k, "row": int(r)} for k, r in pockets],
            "n_train": len(tr_p), "per_pocket": args.per_pocket}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("saved latents", np.concatenate(lat).shape)


if __name__ == "__main__":
    main()

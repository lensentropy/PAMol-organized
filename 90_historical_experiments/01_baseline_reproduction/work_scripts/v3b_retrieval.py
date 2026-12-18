"""V3b: use the learned mixture as a *retrieval prior* instead of a condition generator.

Pure regression to a mixture loses to borrowing real conditions (validity 0.65 vs 0.94), because a
predicted mean is off-manifold. This variant keeps real conditions but ranks the donor ligands by
their likelihood under the pocket-conditioned mixture, so the borrowed ligands match what the model
believes this pocket can bind. Same generator, same budget as V2.
"""
import argparse
import csv
import json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(W / "v3/mog40_best.pt"))
    ap.add_argument("--set", choices=["dev", "independent"], required=True)
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--min-qed", type=float, default=0.75)
    ap.add_argument("--logp-range", default="-0.4,5.6")
    ap.add_argument("--prop-weight", type=float, default=0.0,
                    help="penalty weight for deviating from the pocket-predicted property profile")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    ck = torch.load(args.ckpt, map_location="cpu")
    model = MoGConditioner(k=ck["k"]).to(device).eval()
    model.load_state_dict(ck["model"])

    cstar = np.load(W / "inversion/c_star_train.npy", mmap_mode="r")
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    keys = np.array([r["pdb_path"].split("/")[0] for r in rows])

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    lo, hi = [float(x) for x in args.logp_range.split(",")]
    allowed = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        allowed[i] = QED.qed(m) >= args.min_qed and lo <= Descriptors.MolLogP(m) <= hi
    print(f"allowed donors {allowed.sum()}/{len(rows)}", flush=True)

    tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
    tape_test = np.load(FEAT / "proteinbert_test_768.npy", mmap_mode="r")
    if args.set == "dev":
        split = json.load(open(W / "dev_split/dev_split.json"))
        idx = json.loads((W / "dev_docking/index.json").read_text())
        drow = [int(r) for r in split["dev_rows"] if str(r) in idx][:20]
        feat_row = np.load(W / "adapter_data/train.npz")["feat_row"]
        X = np.asarray(tape[feat_row[drow]], dtype=np.float32)
        names = [str(r) for r in drow]
        dev_set = set(split["dev_pockets"])
        allowed = allowed & np.array([k not in dev_set for k in keys])   # no dev self-donation
    else:
        man = json.loads((W / "independent/manifest.json").read_text())
        X = np.asarray(tape_test[[e["tape_row"] for e in man]], dtype=np.float32)
        names = [e["key"] for e in man]

    Xn = (X - ck["xm"]) / ck["xs"]
    C = torch.from_numpy(np.asarray(cstar, dtype=np.float32)).to(device)
    allowed_t = torch.from_numpy(allowed).to(device)
    # ligand property table in the same normalisation the property head was trained on
    props = np.zeros((len(rows), 3), dtype=np.float32)
    for i, r in enumerate(rows):
        m = Chem.MolFromSmiles(r["smiles"])
        if m is not None:
            props[i] = [m.GetNumHeavyAtoms(), Descriptors.MolLogP(m), QED.qed(m)]
    P = torch.from_numpy((props - ck["pm"]) / ck["ps"]).to(device)

    g = C_Generator.load(f"{REPO}/storage/cross_dock/mol_cross/2000_generator.pth").to(device).eval()
    lat, ids = [], []
    with torch.no_grad():
        for i in range(len(Xn)):
            x = torch.from_numpy(Xn[i:i + 1]).to(device)
            logits, mu, logvar, prop_pred = model(x)
            logw = F.log_softmax(logits, -1)[0]                       # (K,)
            mu, logvar = mu[0], logvar[0]                             # (K,L)
            # log-likelihood of every donor under the mixture, in chunks
            best = torch.full((C.shape[0],), -1e9, device=device)
            for s in range(0, C.shape[0], 8192):
                chunk = C[s:s + 8192]
                var = torch.exp(logvar)
                comp = -0.5 * (((chunk.unsqueeze(0) - mu.unsqueeze(1)) ** 2) / var.unsqueeze(1)
                               + logvar.unsqueeze(1)).sum(-1)          # (K, chunk)
                best[s:s + 8192] = torch.logsumexp(logw.unsqueeze(1) + comp, dim=0)
            if args.prop_weight > 0:
                dev = ((P - prop_pred[0].unsqueeze(0)) ** 2).sum(-1)
                best = best - args.prop_weight * dev
            best = best.masked_fill(~allowed_t, -1e9)
            order = torch.argsort(-best)
            seen, chosen = set(), []
            for j in order.tolist():
                if best[j] < -1e8:
                    continue
                if keys[j] in seen:
                    continue
                seen.add(keys[j])
                chosen.append(j)
                if len(chosen) == args.k:
                    break
            cond = np.asarray(cstar[chosen], dtype=np.float32)
            z = torch.zeros(len(cond), 512, device=device)
            out = g.model(torch.cat([z, torch.from_numpy(cond).to(device)], 1))
            lat.append(out.cpu().numpy())
            ids.append(np.full(len(cond), i, dtype=np.int32))
            if (i + 1) % 10 == 0:
                print(f"{i+1}/{len(Xn)}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "latents.npy", np.concatenate(lat).astype(np.float32))
    np.save(out / "pocket_index.npy", np.concatenate(ids))
    (out / "keys.json").write_text(json.dumps(names, indent=1))
    print("saved", np.concatenate(lat).shape, "->", out)


if __name__ == "__main__":
    main()

"""V3 affinity surrogate: pocket-conditioned ranking of generated molecules.

Labels are local-Vina scores on held-out training pockets (the cheap fidelity). Two model families:
  * molecule-only MLP (is the ligand enough?)
  * pocket-conditioned MLP (does the pocket add anything?)
Training mixes MSE with a within-pocket pairwise ranking loss, which is what selection actually needs.
Validation is by POCKET, and the headline metric is within-pocket Spearman.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")


def featurize(d):
    ids = np.load(d / "pocket_index.npy")
    smis = json.load(open(d / "smiles.json"))
    meta = json.loads((d / "meta.json").read_text())
    scores = {}
    if (d / "dock_per_molecule.json").exists():
        for x in json.load(open(d / "dock_per_molecule.json"))["per_ligand"]:
            if x.get("vina") is not None:
                scores[x["smiles"]] = x["vina"]
    tape = np.load(FEAT / "proteinbert_train_768.npy", mmap_mode="r")
    feat_row = np.load(W / "adapter_data/train.npz")["feat_row"]

    fps, descs, poc, y, pid, smis_ok = [], [], [], [], [], []
    for i, s in enumerate(smis):
        if not s or s not in scores:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        arr = np.zeros(2048, dtype=np.float32)
        AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
        fps.append(arr)
        descs.append([m.GetNumHeavyAtoms(), Descriptors.MolLogP(m), QED.qed(m),
                      Descriptors.TPSA(m), rdMolDescriptors.CalcNumRings(m),
                      Descriptors.MolWt(m) / 500.0])
        n = int(ids[i])
        poc.append(np.asarray(tape[feat_row[meta["pockets"][n]["row"]]], dtype=np.float32))
        y.append(scores[s])
        pid.append(n)
        smis_ok.append(s)
    return (np.stack(fps), np.asarray(descs, dtype=np.float32),
            np.stack(poc), np.asarray(y, dtype=np.float32), np.asarray(pid), smis_ok)


class Net(nn.Module):
    def __init__(self, mol_dim, pocket_dim=0, hidden=512):
        super().__init__()
        self.pocket_dim = pocket_dim
        d = mol_dim + pocket_dim
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden // 2, 1))

    def forward(self, mol, pocket=None):
        x = mol if self.pocket_dim == 0 else torch.cat([mol, pocket], 1)
        return self.net(x).squeeze(-1)


def rank_metrics(model, fp, de, pk, y, pid, use_pocket):
    model.eval()
    with torch.no_grad():
        m = torch.from_numpy(np.asarray(fp, dtype=np.float32)).cuda()
        d = torch.from_numpy(np.asarray(de, dtype=np.float32)).cuda()
        p = torch.from_numpy(np.asarray(pk, dtype=np.float32)).cuda() if use_pocket else None
        pred = model(torch.cat([m, d], 1), p).cpu().numpy()
    from scipy.stats import spearmanr, pearsonr
    rhos = []
    by = defaultdict(list)
    for i, k in enumerate(pid):
        by[k].append(i)
    for k, ix in by.items():
        if len(ix) < 5:
            continue
        r = spearmanr(pred[ix], y[ix])[0]
        if not np.isnan(r):
            rhos.append(r)
    mae = float(np.mean(np.abs(pred - y)))
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    pear = float(pearsonr(pred, y)[0]) if np.std(pred) > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "pearson": pear,
            "within_pocket_spearman": float(np.mean(rhos)) if rhos else float("nan"),
            "n_pockets": len(rhos), "pred": pred}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(W / "surrogate_v3"))
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank-weight", type=float, default=0.5)
    ap.add_argument("--out", default=str(W / "surrogate_v3/model.pt"))
    args = ap.parse_args()

    d = Path(args.dir)
    fp, de, pk, y, pid, smis_ok = featurize(d)
    n_tr = json.loads((d / "meta.json").read_text())["n_train"]
    # molecule-level split: a molecule must not appear in both training and validation pockets,
    # otherwise the model memorises the ligand and the ranking metric is inflated
    rng = np.random.RandomState(0)
    mols = sorted(set(smis_ok))
    rng.shuffle(mols)
    tr_mols = set(mols[:int(0.75 * len(mols))])
    tr = np.array([s in tr_mols for s in smis_ok])
    va = ~tr
    print(f"unique molecules {len(mols)} | train {len(tr_mols)} val {len(mols) - len(tr_mols)}", flush=True)
    print(f"molecules {len(y)} | train {tr.sum()} ({len(set(pid[tr]))} pockets) "
          f"| val {va.sum()} ({len(set(pid[va]))} pockets)", flush=True)

    ym, ys = y[tr].mean(), y[tr].std() + 1e-6
    mol = np.concatenate([fp, de], 1)
    res = {}
    for use_pocket in (False, True):
        torch.manual_seed(0)
        pdim = 768 if use_pocket else 0
        net = Net(mol.shape[1], pdim).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        best = {"within_pocket_spearman": -9}
        for ep in range(1, args.epochs + 1):
            net.train()
            perm = np.random.permutation(np.flatnonzero(tr))
            for s in range(0, len(perm), 128):
                ix = perm[s:s + 128]
                if len(ix) < 8:
                    continue
                m = torch.from_numpy(np.asarray(mol[ix], dtype=np.float32)).cuda()
                p = torch.from_numpy(np.asarray(pk[ix], dtype=np.float32)).cuda() if use_pocket else None
                t = torch.from_numpy((y[ix] - ym) / ys).cuda()
                pred = net(m, p)
                loss = F.mse_loss(pred, t)
                # within-pocket pairwise ranking
                groups = defaultdict(list)
                for j, k in enumerate(pid[ix]):
                    groups[k].append(j)
                rl = []
                for k, js in groups.items():
                    for a in range(len(js)):
                        for b in range(a + 1, len(js)):
                            i, j2 = js[a], js[b]
                            sgn = torch.sign(t[i] - t[j2])
                            if sgn == 0:
                                continue
                            rl.append(F.softplus(-sgn * (pred[i] - pred[j2])))
                if rl:
                    loss = loss + args.rank_weight * torch.stack(rl).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if ep % 50 == 0 or ep == args.epochs:
                met = rank_metrics(net, mol[va], np.zeros((va.sum(), 0)), pk[va], y[va], pid[va], use_pocket)
                print(f"[{'pocket' if use_pocket else 'mol-only'}] ep{ep} "
                      f"mae {met['mae']:.2f} rmse {met['rmse']:.2f} pearson {met['pearson']:+.3f} "
                      f"rho {met['within_pocket_spearman']:+.3f}", flush=True)
                if met["within_pocket_spearman"] > best["within_pocket_spearman"]:
                    best = {**{k: v for k, v in met.items() if k != "pred"}, "epoch": ep}
                    torch.save({"model": net.state_dict(), "use_pocket": use_pocket,
                                "mol_dim": mol.shape[1], "ym": ym, "ys": ys, **best}, args.out)
        res["pocket" if use_pocket else "mol_only"] = best
    (Path(args.out).parent / "surrogate_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

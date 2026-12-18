"""DDC decoder support boundary: how does real-ligand reconstruction depend on ligand size?

Decodes a size-stratified sample of *real* training ligands (cached DDC latents) and reports
decode validity / exact recovery / heavy-atom error per size bin. This quantifies the region of
chemical space the decoder can represent at all -- the ceiling for any conditioning improvement.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(args.code.resolve()))
    from core import labels, read_json, write_json
    from run import Experiment
    import torch

    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    experiment = Experiment(args.root, args.out)

    files = read_json(experiment.v7 / "data.json")["files"]
    bank = np.load(files["train_mol"]["path"], mmap_mode="r")
    mask = np.load(files["train_mask"]["path"], allow_pickle=False).reshape(-1)
    train = np.load(experiment.src / "train_indices.npy", allow_pickle=False)
    smiles = {}
    with (experiment.v7 / "train_smiles.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            smiles[int(row["row"])] = row["smiles"]

    rng = np.random.default_rng(args.seed)
    pool = train[mask[train] == 1]
    take = rng.choice(pool, size=min(args.samples, len(pool)), replace=False)
    latents = np.asarray(bank[take], dtype=np.float32)
    if not np.isfinite(latents).all():
        raise ValueError("non-finite cached latents")

    ids = np.asarray(take)
    exp = args.out / "decode"
    experiment.decode(exp, latents, ids, 0.0, args.seed)
    rows = labels(exp / "decoded.csv", len(ids))

    report = []
    for i, row_id in enumerate(ids):
        src = Chem.MolFromSmiles(smiles[int(row_id)])
        if src is None:
            continue
        target = Chem.MolToSmiles(src)
        decoded = rows[i].get("canonical", "")
        ok = rows[i].get("valid", "0") == "1"
        out = Chem.MolFromSmiles(decoded) if ok else None
        report.append(dict(
            row=int(row_id), ha=src.GetNumHeavyAtoms(), valid=int(ok),
            exact=int(ok and decoded == target),
            ha_decoded=(out.GetNumHeavyAtoms() if out else None),
        ))

    bins = [(0, 19), (20, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49), (50, 60), (61, 100)]
    table = []
    for lo, hi in bins:
        sub = [r for r in report if lo <= r["ha"] <= hi]
        if not sub:
            continue
        valid = sum(r["valid"] for r in sub)
        exact = sum(r["exact"] for r in sub)
        err = [abs(r["ha_decoded"] - r["ha"]) for r in sub if r["ha_decoded"] is not None]
        table.append(dict(bin=f"{lo}-{hi}", n=len(sub), valid=valid,
                          valid_rate=round(valid / len(sub), 3),
                          exact=exact, exact_rate=round(exact / len(sub), 3),
                          ha_err_mean=round(float(np.mean(err)), 2) if err else None))
    write_json(args.out / "results.json", dict(n=len(report), table=table, rows=report))
    print(f"decoded {len(report)} real training ligands")
    print(f"{'size bin':>9} {'n':>5} {'valid':>6} {'valid%':>7} {'exact':>6} {'exact%':>7} {'HAerr':>6}")
    for t in table:
        print(f"{t['bin']:>9} {t['n']:>5} {t['valid']:>6} {t['valid_rate']*100:>6.1f}% "
              f"{t['exact']:>6} {t['exact_rate']*100:>6.1f}% {str(t['ha_err_mean']):>6}")


if __name__ == "__main__":
    main()

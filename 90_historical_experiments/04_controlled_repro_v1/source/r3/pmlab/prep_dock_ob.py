#!/usr/bin/env python3
"""Select first-100 valid molecules/pocket and prepare old-style PDBQT via OpenBabel."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from openbabel import pybel

RDLogger.DisableLog("rdApp.*")


def prep(args):
    smi, dest = args
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest.name, True
    try:
        m = pybel.readstring("smi", smi)
        m.addh()
        m.make3D(forcefield="mmff94", steps=100)
        m.localopt()
        txt = m.write("pdbqt")
        if not txt or "ATOM" not in txt:
            return dest.name, False
        dest.write_text(txt)
        return dest.name, True
    except Exception:
        return dest.name, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--decoded", required=True)
    ap.add_argument("--attempts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    dec = pd.read_csv(args.decoded)
    att = pd.read_csv(args.attempts)
    att = att.reset_index(drop=True); att["idx"] = np.arange(len(att))
    df = att.merge(dec[["idx", "smiles", "valid"]], on="idx", how="left").sort_values(["row_index", "attempt"])
    out = Path(args.out); (out / "ligands").mkdir(parents=True, exist_ok=True)
    selected = []
    for row, g in df.groupby("row_index", sort=True):
        seen = set(); n = 0
        for r in g.itertuples(index=False):
            if not bool(r.valid) or not isinstance(r.smiles, str):
                continue
            m = Chem.MolFromSmiles(r.smiles)
            if m is None:
                continue
            can = Chem.MolToSmiles(m)
            if can in seen:
                continue
            seen.add(can); n += 1
            uid = hashlib.md5((str(row) + "|" + can).encode()).hexdigest()[:12]
            selected.append(dict(row_index=int(row), key=str(r.key), attempt=int(r.attempt),
                                 smiles=can, uid=uid, ligand=f"ligands/{uid}.pdbqt"))
            if n >= args.limit:
                break
    tasks = [(r["smiles"], out / r["ligand"]) for r in selected]
    with Pool(args.workers) as pool:
        ok = pool.map(prep, tasks)
    good = {Path(r["ligand"]).name for r, (_, yes) in zip(selected, ok) if yes}
    rows = [r for r in selected if Path(r["ligand"]).name in good]
    pd.DataFrame(rows).to_csv(out / "selected.csv", index=False)
    print(json.dumps({"model": args.model, "selected": len(selected), "prepared": len(rows),
                      "failed": len(selected) - len(rows)}), flush=True)


if __name__ == "__main__":
    main()

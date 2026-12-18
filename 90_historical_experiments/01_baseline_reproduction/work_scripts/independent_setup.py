"""Independent test set: manifest + receptors + reference docking.

The 47 official-test pockets that the session never touched. Same distribution as the paper's
benchmark, but no part of the pipeline (generation, selection, early stopping, tuning) has seen them.
"""
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
ROOTS = [Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10"),
         Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
         Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]
OUT = W / "independent"


def build_manifest():
    sp = torch.load("/root/autodl-tmp/data/official/split_by_name.pt", map_location="cpu")
    test = sp["test"]
    import csv
    used = {r["pdb_path"].split("/")[0] for r in
            csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv"))}
    seen, entries = set(), []
    for i, (pdb, sdf) in enumerate(test):
        k = pdb.split("/")[0]
        if k in used or k in seen:
            continue
        seen.add(k)
        entries.append({"key": k, "pdb_rel": pdb, "sdf_rel": sdf, "tape_row": i})
    (OUT / "manifest.json").write_text(json.dumps(entries, indent=1))
    return entries


def do_pocket(e):
    k = e["key"]
    d = OUT / "receptors" / k
    d.mkdir(parents=True, exist_ok=True)
    pdb = next((r / e["pdb_rel"] for r in ROOTS if (r / e["pdb_rel"]).exists()), None)
    sdf = next((r / e["sdf_rel"] for r in ROOTS if (r / e["sdf_rel"]).exists()), None)
    if pdb is None or sdf is None:
        return {"key": k, "status": "missing_input"}
    rec = d / "receptor.pdbqt"
    if not rec.exists():
        subprocess.run(["obabel", "-i", "pdb", str(pdb), "-o", "pdbqt", "-O", str(rec), "-xr"],
                       capture_output=True, text=True)
    if not rec.exists():
        return {"key": k, "status": "obabel_failed"}
    m = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=False)
    if m is None:
        return {"key": k, "status": "sdf_failed"}
    conf = m.GetConformer()
    xyz = np.array([[conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y, conf.GetAtomPosition(a).z]
                    for a in range(m.GetNumAtoms())])
    center = xyz.mean(0)
    size = np.maximum(xyz.max(0) - xyz.min(0) + 10.0, 20.0)
    lig = d / "reference.pdbqt"
    if not lig.exists():
        subprocess.run(["obabel", "-i", "sdf", str(sdf), "-o", "pdbqt", "-O", str(lig)],
                       capture_output=True, text=True)
    if not lig.exists():
        return {"key": k, "status": "ligand_prep_failed"}
    out = d / "reference_out.pdbqt"
    if not out.exists():
        subprocess.run(["vina", "--receptor", str(rec), "--ligand", str(lig),
                        "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}",
                        "--center_z", f"{center[2]:.3f}",
                        "--size_x", f"{size[0]:.1f}", "--size_y", f"{size[1]:.1f}",
                        "--size_z", f"{size[2]:.1f}", "--exhaustiveness", "8", "--cpu", "1",
                        "--seed", "0", "--out", str(out)], capture_output=True, text=True)
    score = None
    if out.exists():
        for line in out.read_text(errors="replace").splitlines():
            if line.startswith("REMARK VINA RESULT"):
                score = float(line.split()[3])
                break
    if score is None:
        return {"key": k, "status": "dock_failed"}
    return {"key": k, "status": "ok", "receptor": str(rec),
            "box": [*[round(float(v), 3) for v in center], *[round(float(v), 1) for v in size]],
            "ref_vina": score}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    entries = build_manifest()
    if args.limit:
        entries = entries[: args.limit]
    print(f"independent pockets: {len(entries)}", flush=True)
    (OUT / "receptors").mkdir(parents=True, exist_ok=True)
    index = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, r in enumerate(ex.map(do_pocket, entries)):
            if r["status"] == "ok":
                index[r["key"]] = {k: v for k, v in r.items() if k != "status"}
            if (n + 1) % 10 == 0:
                print(f"{n+1}/{len(entries)} done, {len(index)} ok", flush=True)
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    print(f"receptors ready: {len(index)}/{len(entries)}")


if __name__ == "__main__":
    main()

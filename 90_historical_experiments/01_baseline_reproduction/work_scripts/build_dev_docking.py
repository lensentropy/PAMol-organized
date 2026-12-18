"""Build dev-pocket receptors + reference scores in parallel (subset for the full validation).

The sequential builder needed ~3 min/pocket; 20 pockets in parallel take a few minutes.
"""
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
ROOTS = [Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10"),
         Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
         Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]


def locate(rel):
    for root in ROOTS:
        pdb = root / rel
        if not pdb.exists():
            continue
        stem = pdb.name.replace("_pocket10.pdb", "")
        for cand in (pdb.parent / f"{stem}.sdf", pdb.with_suffix(".sdf")):
            if cand.exists():
                return pdb, cand
    return None, None


def work(job):
    i, rel, outdir = job
    d = Path(outdir) / f"{i:06d}"
    d.mkdir(parents=True, exist_ok=True)
    pdb, sdf = locate(rel)
    if pdb is None or sdf is None:
        return None
    rec = d / "receptor.pdbqt"
    if not rec.exists():
        subprocess.run(["obabel", "-i", "pdb", str(pdb), "-o", "pdbqt", "-O", str(rec), "-xr"],
                       capture_output=True, text=True)
    if not rec.exists():
        return None
    m = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=False)
    if m is None:
        return None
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
        return None
    out = d / "reference_out.pdbqt"
    if not out.exists():
        subprocess.run(["vina", "--receptor", str(rec), "--ligand", str(lig),
                        "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}",
                        "--center_z", f"{center[2]:.3f}",
                        "--size_x", f"{size[0]:.1f}", "--size_y", f"{size[1]:.1f}",
                        "--size_z", f"{size[2]:.1f}",
                        "--exhaustiveness", "8", "--cpu", "1", "--seed", "0", "--out", str(out)],
                       capture_output=True, text=True)
    score = None
    if out.exists():
        for line in out.read_text(errors="replace").splitlines():
            if line.startswith("REMARK VINA RESULT"):
                score = float(line.split()[3])
                break
    if score is None:
        return None
    return {"row": i, "receptor_pdbqt": str(rec),
            "box": [*[round(float(v), 3) for v in center], *[round(float(v), 1) for v in size]],
            "ref_vina": score}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    split = json.load(open(W / "dev_split/dev_split.json"))
    rows = list(__import__("csv").DictReader(open(W / "official_space/train_rows.csv")))
    dev_rows = split["dev_rows"][: args.n]
    outdir = W / "dev_docking"
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(int(i), rows[int(i)]["pdb_path"], str(outdir)) for i in dev_rows]
    print(f"building {len(jobs)} dev receptors with {args.workers} workers", flush=True)

    index = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(work, jobs)):
            if r:
                index[str(r["row"])] = r
            if (k + 1) % 5 == 0:
                print(f"{k+1}/{len(jobs)} done, {len(index)} ok", flush=True)
    (outdir / "index.json").write_text(json.dumps(index, indent=1))
    print(f"wrote {outdir/'index.json'} with {len(index)} pockets")


if __name__ == "__main__":
    main()

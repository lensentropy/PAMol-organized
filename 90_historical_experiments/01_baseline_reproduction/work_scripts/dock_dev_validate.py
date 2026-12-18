"""Full (docking) validation on dev pockets: latents -> SMILES -> Vina -> HighAff per pocket."""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")




def dock_one(job):
    smi, rec, box, wd = job
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=150)
    except Exception:  # noqa: BLE001
        pass
    h = hashlib.md5(smi.encode()).hexdigest()[:12]
    sdf, pdbqt, out = Path(wd) / f"{h}.sdf", Path(wd) / f"{h}.pdbqt", Path(wd) / f"{h}_out.pdbqt"
    if not out.exists():
        Chem.MolToMolFile(m, str(sdf))
        subprocess.run(["obabel", "-i", "sdf", str(sdf), "-o", "pdbqt", "-O", str(pdbqt)],
                       capture_output=True, text=True)
        if not pdbqt.exists():
            return None
        cx, cy, cz, sx, sy, sz = box
        subprocess.run(["vina", "--receptor", rec, "--ligand", str(pdbqt),
                        "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
                        "--size_x", f"{sx:.1f}", "--size_y", f"{sy:.1f}", "--size_z", f"{sz:.1f}",
                        "--exhaustiveness", "8", "--cpu", "1", "--seed", "0", "--out", str(out)],
                       capture_output=True, text=True)
    if not out.exists():
        return None
    for line in out.read_text(errors="replace").splitlines():
        if line.startswith("REMARK VINA RESULT"):
            return {"smiles": smi, "vina": float(line.split()[3])}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=5, help="molecules per pocket to dock")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    d = Path(args.dir)
    lat = np.load(d / "latents.npy")
    ids = np.load(d / "pocket_index.npy")
    if lat.ndim == 2:
        lat = lat[:, None, :]
    smis = json.loads((d / "smiles.json").read_text())
    idx = json.load(open(args.index))

    per = {}
    jobs = []
    for pid in np.unique(ids):
        row = str(int(pid))
        if row not in idx:
            continue
        wd = d / f"p{pid}"
        wd.mkdir(exist_ok=True)
        n = 0
        for i in np.flatnonzero(ids == pid):
            s = smis[i]
            if not s:
                continue
            jobs.append((s, idx[row]["receptor_pdbqt"], idx[row]["box"], str(wd)))
            n += 1
            if n >= args.limit:
                break

    scores = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(dock_one, jobs)):
            if r:
                scores.setdefault(r["smiles"], r["vina"])

    for pid in np.unique(ids):
        row = str(int(pid))
        if row not in idx:
            continue
        vals = []
        for i in np.flatnonzero(ids == pid):
            s = smis[i]
            if s and s in scores:
                vals.append(scores[s])
        if vals:
            per[row] = {"n": len(vals), "vina": float(np.mean(vals)),
                        "ref": idx[row]["ref_vina"],
                        "better": float(np.mean(np.array(vals) < idx[row]["ref_vina"]))}

    if not per:
        print("no molecules docked")
        return
    agg = {"pockets": len(per),
           "vina": round(float(np.mean([v["vina"] for v in per.values()])), 3),
           "high_affinity": round(float(np.mean([v["better"] for v in per.values()])), 3),
           "delta": round(float(np.mean([v["vina"] - v["ref"] for v in per.values()])), 3)}
    Path(args.out).write_text(json.dumps({"aggregate": agg, "per_pocket": per}, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()

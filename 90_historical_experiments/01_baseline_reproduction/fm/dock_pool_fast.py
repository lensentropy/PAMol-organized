"""Same protocol as dock_dev_validate.py, but every Vina call has a wall-clock timeout.

The generated molecules can carry many rotatable bonds, and a handful of them make Vina run for
minutes on a single ligand (measured: >7 min with exhaustiveness 8). Without a timeout one bad
molecule stalls the whole pool, so the search budget is capped per ligand and recorded as a
failure instead of silently hanging.

    python dock_pool_fast.py --dir pools/res_ot --index test47_index.json --limit 10 --timeout 90
"""
import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


def dock_one(job):
    smi, rec, box, wd, tmo = job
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
        try:
            subprocess.run(["vina", "--receptor", rec, "--ligand", str(pdbqt),
                            "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
                            "--size_x", f"{sx:.1f}", "--size_y", f"{sy:.1f}", "--size_z", f"{sz:.1f}",
                            "--exhaustiveness", "8", "--cpu", "1", "--seed", "0", "--out", str(out)],
                           capture_output=True, text=True, timeout=tmo)
        except subprocess.TimeoutExpired:
            return {"smiles": smi, "vina": None, "timeout": True}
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
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    d = Path(args.dir)
    ids = np.load(d / "pocket_index.npy")
    smis = json.loads((d / "smiles.json").read_text())
    idx = json.load(open(args.index))

    jobs, order = [], []
    for pid in np.unique(ids):
        row = str(int(pid))
        if row not in idx:
            continue
        wd = d / f"p{pid}"
        wd.mkdir(exist_ok=True)
        n = 0
        for i in np.flatnonzero(ids == pid):
            s = smis[i] if i < len(smis) else None
            if not s:
                continue
            jobs.append((s, idx[row]["receptor_pdbqt"], idx[row]["box"], str(wd), args.timeout))
            order.append(row)
            n += 1
            if n >= args.limit:
                break
    print(f"{len(jobs)} dockings queued (limit {args.limit}/pocket, timeout {args.timeout}s)", flush=True)

    scores, n_timeout, t0 = {}, 0, time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(dock_one, jobs)):
            if r and r.get("vina") is not None:
                scores.setdefault(r["smiles"], r["vina"])
            elif r and r.get("timeout"):
                n_timeout += 1
            if (k + 1) % 50 == 0:
                print(f"{k+1}/{len(jobs)} done, {len(scores)} scored, {n_timeout} timeouts, "
                      f"{time.time()-t0:.0f}s", flush=True)

    per = {}
    for pid in np.unique(ids):
        row = str(int(pid))
        if row not in idx:
            continue
        vals = []
        for i in np.flatnonzero(ids == pid):
            s = smis[i] if i < len(smis) else None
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
           "delta": round(float(np.mean([v["vina"] - v["ref"] for v in per.values()])), 3),
           "timeouts": n_timeout}
    Path(args.out).write_text(json.dumps({"aggregate": agg, "per_pocket": per}, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()

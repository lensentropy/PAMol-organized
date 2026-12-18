"""Re-score ligands under the paper's own docking protocol.

Paper protocol (from the released evaluate.py / docking_2.py):
    qvina2.1 --receptor R --ligand L
             --center_x/y/z = centroid of the receptor's ATOM coordinates
             --size_x/y/z 126                       (a 126 A cube covering the whole receptor)
             --exhaustiveness 16
    score = min affinity over the reported modes, failures dropped (Vina < 0 filter in evaluate.py)

Inputs: a JSON list of {"key": <pocket dir>, "smiles": ...} or the standard matched pool layout.
Outputs: per-ligand scores + aggregate.
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
QVINA = "/root/qvina_pkg/qvina2.1"
WORK = Path("/root/autodl-tmp/work")


def receptor_centroid(pdbqt):
    xs, ys, zs = [], [], []
    for line in open(pdbqt, errors="replace"):
        if line.startswith(("ATOM", "HETATM")):
            try:
                xs.append(float(line[30:38]))
                ys.append(float(line[38:46]))
                zs.append(float(line[46:54]))
            except ValueError:
                continue
    if not xs:
        return None
    return (sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs))


def prep_ligand(smi, wd):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)
    except Exception:  # noqa: BLE001
        pass
    h = hashlib.md5(smi.encode()).hexdigest()[:12]
    sdf = Path(wd) / f"{h}.sdf"
    pdbqt = Path(wd) / f"{h}.pdbqt"
    Chem.MolToMolFile(m, str(sdf))
    subprocess.run(["obabel", "-i", "sdf", str(sdf), "-o", "pdbqt", "-O", str(pdbqt)],
                   capture_output=True, text=True)
    return pdbqt if pdbqt.exists() else None


def dock(job):
    smi, rec, size, exh, wd, tmo = job
    center = receptor_centroid(rec)
    if center is None:
        return None
    lig = prep_ligand(smi, wd)
    if lig is None:
        return None
    out = Path(wd) / (lig.stem + "_out.pdbqt")
    cmd = [QVINA, "--receptor", rec, "--ligand", str(lig),
           "--center_x", f"{center[0]:.4f}", "--center_y", f"{center[1]:.4f}",
           "--center_z", f"{center[2]:.4f}",
           "--size_x", str(size), "--size_y", str(size), "--size_z", str(size),
           "--exhaustiveness", str(exh), "--cpu", "1", "--out", str(out)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=tmo)
    except subprocess.TimeoutExpired:
        return {"smiles": smi, "vina": None, "timeout": True}
    vals = []
    for line in (r.stdout or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                vals.append(float(parts[1]))
            except ValueError:
                continue
    score = min(vals) if vals else None
    return {"smiles": smi, "vina": score, "n_modes": len(vals)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="json list of {key, smiles}")
    ap.add_argument("--size", type=int, default=126)
    ap.add_argument("--exhaustiveness", type=int, default=16)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--receptor-map", default="", help="json {key: receptor.pdbqt} for dev pockets")
    args = ap.parse_args()

    pairs = json.loads(Path(args.pairs).read_text())
    rmap = json.loads(Path(args.receptor_map).read_text()) if args.receptor_map else {}
    if args.limit:
        pairs = pairs[: args.limit]
    tmp = Path(tempfile.mkdtemp(prefix="qv_", dir="/root/autodl-tmp"))
    jobs = []
    for p in pairs:
        rec = Path(rmap[p["key"]]) if p["key"] in rmap else WORK / "docking" / p["key"] / "receptor.pdbqt"
        if not rec.exists():                      # directories are prefixed with an index
            hits = sorted((WORK / "docking").glob("*" + p["key"] + "/receptor.pdbqt"))
            rec = hits[0] if hits else rec
        if not rec.exists():
            continue
        wd = tmp / hashlib.md5((p["key"] + p["smiles"]).encode()).hexdigest()[:16]
        wd.mkdir(exist_ok=True)
        jobs.append((p["smiles"], str(rec), args.size, args.exhaustiveness, str(wd), args.timeout))
    print(f"{len(jobs)} dockings queued (size {args.size}, exh {args.exhaustiveness})", flush=True)

    res = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, x in enumerate(ex.map(dock, jobs)):
            if x:
                x["key"] = pairs[k]["key"] if k < len(pairs) else None
                res.append(x)
            if (k + 1) % 20 == 0:
                ok = sum(1 for y in res if y.get("vina") is not None)
                print(f"{k+1}/{len(jobs)} done, {ok} scored", flush=True)

    scored = [x for x in res if x.get("vina") is not None]
    neg = [x for x in scored if x["vina"] < 0]
    agg = {"n": len(res), "scored": len(scored), "negative": len(neg),
           "mean_all": round(float(np.mean([x["vina"] for x in scored])), 3) if scored else None,
           "mean_negative": round(float(np.mean([x["vina"] for x in neg])), 3) if neg else None}
    Path(args.out).write_text(json.dumps({"aggregate": agg, "per_ligand": res}, indent=1))
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()

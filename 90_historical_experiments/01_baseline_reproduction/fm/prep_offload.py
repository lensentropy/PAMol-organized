"""Prepare a self-contained docking bundle for the BSCC CPU cluster.

T6 (CentOS 7, glibc 2.17) has a static Vina 1.2.7 but no rdkit, so ligand preparation stays
here (GPU box, needs rdkit+obabel) and only the Vina search is offloaded.

Bundle layout (written to OUT/):
    receptors/<row>_<key>.pdbqt
    ligands/<sha12>.pdbqt
    refs/<row>_<key>.pdbqt
    jobs_local.jsonl    exhaustiveness 8, per-pocket box  (Step 2)
    jobs_paper.jsonl    exhaustiveness 16, size 126, centroid box (Step 3)
    meta.json

    python prep_offload.py --pools v1_gan main_g27 main_r16
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
FM = Path("/root/autodl-tmp/work/fm")
OUT = FM / "offload"
STAGING = "/root/autodl-tmp/pamol_run_now/audit/staging_test.csv"


def prep_one(job):
    """(smiles, outdir) -> pdbqt path (or None)."""
    smi, outdir = job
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
    sdf = Path(outdir) / f"{h}.sdf"
    pdbqt = Path(outdir) / f"{h}.pdbqt"
    if pdbqt.exists():
        return str(pdbqt)
    Chem.MolToMolFile(m, str(sdf))
    import subprocess
    subprocess.run(["obabel", "-i", "sdf", str(sdf), "-o", "pdbqt", "-O", str(pdbqt)],
                   capture_output=True, text=True)
    return str(pdbqt) if pdbqt.exists() else None


def receptor_centroid(path):
    xs, ys, zs = [], [], []
    for line in open(path, errors="replace"):
        if line.startswith(("ATOM", "HETATM")):
            try:
                xs.append(float(line[30:38])); ys.append(float(line[38:46])); zs.append(float(line[46:54]))
            except ValueError:
                continue
    if not xs:
        return None
    return [sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=["v1_gan", "main_g27", "main_r16"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "receptors").mkdir(parents=True)
    (OUT / "ligands").mkdir(parents=True)
    (OUT / "refs").mkdir(parents=True)

    idx = json.loads((FM / "test47_index.json").read_text())
    man = json.loads(Path("/root/autodl-tmp/work/independent/manifest.json").read_text())
    import csv
    rows = list(csv.DictReader(open(STAGING)))

    # receptors
    recs = {}
    for row, rec in idx.items():
        src = Path(rec["receptor_pdbqt"])
        dst = OUT / "receptors" / f"{int(row):02d}_{rec['key']}.pdbqt"
        shutil.copy(src, dst)
        recs[row] = {"path": str(dst.relative_to(OUT)), "box": rec["box"],
                     "centroid": receptor_centroid(str(dst)), "ref_vina": rec["ref_vina"]}
    print(f"receptors: {len(recs)}")

    # reference ligands
    ref_jobs = []
    for i, e in enumerate(man):
        row = str(i)
        smi = rows[int(e["tape_row"])]["smiles"]
        ref_jobs.append((smi, str(OUT / "refs"), row, e["key"]))
    with mp.Pool(args.workers) as pool:
        out = pool.starmap(_prep_ref, ref_jobs)
    refs = {r["row"]: r for r in out if r}
    print(f"reference ligands: {len(refs)}")

    # generated ligands
    lig_jobs, pending = [], []
    for name in args.pools:
        p = FM / "pools" / name
        if not (p / "smiles.json").exists():
            print(f"skip {name} (no smiles.json)")
            continue
        smis = json.loads((p / "smiles.json").read_text())
        ids = np.load(p / "pocket_index.npy")
        keys = json.loads((p / "keys.json").read_text())
        for i, s in enumerate(smis):
            if not s:
                continue
            lig_jobs.append((s, str(OUT / "ligands")))
            pending.append((name, i, s, int(ids[i]), keys[int(ids[i])]))
    with mp.Pool(args.workers) as pool:
        paths = pool.map(prep_one, lig_jobs)
    print(f"generated ligands: {sum(1 for x in paths if x)} / {len(lig_jobs)}")

    jobs_local, jobs_paper = [], []
    for (name, i, smi, row, key), path in zip(pending, paths):
        if not path:
            continue
        rec = recs[str(row)]
        lig = str(Path(path).relative_to(OUT))
        base = {"pool": name, "pocket": str(row), "key": key, "smiles": smi,
                "receptor": rec["path"], "ligand": lig}
        c, s = rec["box"][:3], rec["box"][3:]
        jobs_local.append({**base, "out": f"out/local_{len(jobs_local):05d}.pdbqt",
                           "center": c, "size": s, "exh": 8, "tag": "local"})
        jobs_paper.append({**base, "out": f"out/paper_{len(jobs_paper):05d}.pdbqt",
                           "center": rec["centroid"], "size": [126, 126, 126], "exh": 16, "tag": "paper"})
    for row, r in refs.items():
        rec = recs[row]
        c, s = rec["box"][:3], rec["box"][3:]
        jobs_local.append({"pool": "ref", "pocket": row, "key": r["key"], "smiles": r["smiles"],
                           "receptor": rec["path"], "ligand": r["ligand"],
                           "out": f"out/ref_{int(row):02d}.pdbqt", "center": c, "size": s,
                           "exh": 8, "tag": "ref"})
        jobs_paper.append({"pool": "ref", "pocket": row, "key": r["key"], "smiles": r["smiles"],
                           "receptor": rec["path"], "ligand": r["ligand"],
                           "out": f"out/refpaper_{int(row):02d}.pdbqt", "center": rec["centroid"],
                           "size": [126, 126, 126], "exh": 16, "tag": "refpaper"})

    (OUT / "jobs_local.jsonl").write_text("\n".join(json.dumps(j) for j in jobs_local) + "\n")
    (OUT / "jobs_paper.jsonl").write_text("\n".join(json.dumps(j) for j in jobs_paper) + "\n")
    (OUT / "meta.json").write_text(json.dumps({
        "pools": args.pools, "n_local_jobs": len(jobs_local), "n_paper_jobs": len(jobs_paper),
        "n_receptors": len(recs), "n_refs": len(refs),
    }, indent=1))
    print(json.dumps({"local": len(jobs_local), "paper": len(jobs_paper)}, indent=1))


def _prep_ref(smi, outdir, row, key):
    p = prep_one((smi, outdir))
    if not p:
        return None
    stem = Path(p)
    dst = stem.parent / f"r{int(row):02d}_{key}.pdbqt"
    shutil.copy(p, dst)
    return {"row": row, "key": key, "smiles": smi, "ligand": str(dst.relative_to(OUT))}

if __name__ == "__main__":
    main()


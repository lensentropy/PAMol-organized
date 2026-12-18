"""Dock generated molecules against the 47 official test pockets (parallel, resumable).

Input: a metrics JSON produced by decode_grouped.py with per-pocket `canon` SMILES lists.
For each pocket: embed up to --limit unique molecules (ETKDG), convert to pdbqt with obabel,
dock into the pocket's box (from reference_docking.json). Scores are parsed from REMARK VINA RESULT.
"""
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

DOCK = Path("/root/autodl-tmp/work/docking")
GEN = DOCK / "gen"
EXH = 8


def prep_and_dock(args):
    i, key, smi, box = args
    d = GEN / f"{i:02d}_{key}"
    d.mkdir(parents=True, exist_ok=True)
    # deterministic name so an interrupted run resumes instead of redoing work
    h = hashlib.md5(smi.encode()).hexdigest()[:12]
    sdf = d / f"{h}.sdf"
    pdbqt = d / f"{h}.pdbqt"
    out = d / f"{h}_out.pdbqt"
    if out.exists():
        score = None
        for line in out.read_text(errors="replace").splitlines():
            if line.startswith("REMARK VINA RESULT"):
                score = float(line.split()[3])
                break
        return {"row": i, "key": key, "smiles": smi, "score": score, "cached": True}
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {"row": i, "key": key, "smiles": smi, "score": None, "err": "rdkit_parse"}
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
        return {"row": i, "key": key, "smiles": smi, "score": None, "err": "embed_failed"}
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)
    except Exception:  # noqa: BLE001
        pass
    Chem.MolToMolFile(m, str(sdf))
    p = subprocess.run(["obabel", "-i", "sdf", str(sdf), "-o", "pdbqt", "-O", str(pdbqt)],
                       capture_output=True, text=True)
    if not pdbqt.exists():
        return {"row": i, "key": key, "smiles": smi, "score": None, "err": "obabel_failed"}
    cx, cy, cz, sx, sy, sz = box
    v = subprocess.run([
        "vina", "--receptor", str(DOCK / f"{i:02d}_{key}" / "receptor.pdbqt"),
        "--ligand", str(pdbqt),
        "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
        "--size_x", f"{sx:.1f}", "--size_y", f"{sy:.1f}", "--size_z", f"{sz:.1f}",
        "--exhaustiveness", str(EXH), "--cpu", "1", "--seed", "0", "--out", str(out),
    ], capture_output=True, text=True)
    score = None
    if out.exists():
        for line in out.read_text(errors="replace").splitlines():
            if line.startswith("REMARK VINA RESULT"):
                score = float(line.split()[3])
                break
    err = None if score is not None else v.stderr[-200:]
    return {"row": i, "key": key, "smiles": smi, "score": score, "err": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="/root/autodl-tmp/work/testgen_z0.25/metrics_t0.0.json")
    ap.add_argument("--tag", default="matched")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default="/root/autodl-tmp/work/docking/gen_scores.json")
    args = ap.parse_args()

    refs = json.load(open(DOCK / "reference_docking.json"))
    metrics = json.load(open(args.metrics))[args.tag]["per_pocket"]

    jobs = []
    for i_s, rec in refs.items():
        if rec.get("status") != "ok":
            continue
        i = int(i_s)
        per = metrics.get(str(i), {})
        smis = per.get("canon", [])
        seen, uniq = set(), []
        for s in smis:
            if s in seen:
                continue
            seen.add(s)
            uniq.append(s)
        box = [*rec["box_center"], *rec["box_size"]]
        for s in uniq[: args.limit]:
            jobs.append((i, rec["key"], s, box))
    print(f"{len(jobs)} dockings across {len({j[0] for j in jobs})} pockets", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(prep_and_dock, jobs)):
            results.append(r)
            if (k + 1) % 200 == 0:
                ok = sum(1 for x in results if x["score"] is not None)
                print(f"{k+1}/{len(jobs)} done, scored {ok}", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=1))
    ok = [r["score"] for r in results if r["score"] is not None]
    print(f"scored {len(ok)}/{len(results)} | mean {np.mean(ok):.3f} median {np.median(ok):.3f}")


if __name__ == "__main__":
    main()

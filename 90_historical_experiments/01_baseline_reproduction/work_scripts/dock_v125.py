"""Vina 1.2.5 docking, parallelised by POCKET so the maps are computed once per receptor.

Two modes:
  refs  : re-dock the reference ligand of every pocket  -> refs_125.json
  pool  : dock a generation pool (metrics json)         -> gen_scores_125.json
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
from vina import Vina

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"
EXH = 8


def prep_ligand(smi, workdir, tag):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)
    except Exception:  # noqa: BLE001
        pass
    sdf, pdbqt = workdir / f"{tag}.sdf", workdir / f"{tag}.pdbqt"
    Chem.MolToMolFile(m, str(sdf))
    subprocess.run(["obabel", "-i", "sdf", str(sdf), "-o", "pdbqt", "-O", str(pdbqt)],
                   capture_output=True, text=True)
    return pdbqt if pdbqt.exists() else None


def setup(pocket_dir, box):
    v = Vina(sf_name="vina", cpu=1, seed=0, verbosity=0)
    v.set_receptor(str(Path(pocket_dir) / "receptor.pdbqt"))
    cx, cy, cz, sx, sy, sz = box
    v.compute_vina_maps(center=[cx, cy, cz], box_size=[sx, sy, sz])
    return v


def score_one(v, pdbqt, out):
    v.set_ligand_from_file(str(pdbqt))
    v.dock(exhaustiveness=EXH, n_poses=1)
    v.write_pose(str(out), overwrite=True)
    return float(v.energies(n_poses=1)[0][0])


def work_refs(job):
    i, key, box = job
    d = DOCK / f"{i:02d}_{key}"
    lig = d / "reference.pdbqt"
    if not lig.exists():
        return {"row": i, "key": key, "score": None}
    try:
        v = setup(d, box)
        s = score_one(v, lig, d / "reference_125_out.pdbqt")
        return {"row": i, "key": key, "score": s}
    except Exception as exc:  # noqa: BLE001
        return {"row": i, "key": key, "score": None, "err": f"{type(exc).__name__}: {exc}"[:120]}


def work_pool(job):
    i, key, box, smiles = job
    d = DOCK / f"{i:02d}_{key}"
    wd = d / "v125"
    wd.mkdir(exist_ok=True)
    out_rows = []
    try:
        v = setup(d, box)
    except Exception as exc:  # noqa: BLE001
        return [{"row": i, "key": key, "smiles": s, "score": None,
                 "err": f"setup {type(exc).__name__}"} for s in smiles]
    for smi in smiles:
        h = hashlib.md5(smi.encode()).hexdigest()[:12]
        out = wd / f"{h}_out.pdbqt"
        if out.exists():
            sc = None
            for line in out.read_text(errors="replace").splitlines():
                if "REMARK VINA RESULT" in line:
                    sc = float(line.split()[3])
            if sc is not None:
                out_rows.append({"row": i, "key": key, "smiles": smi, "score": sc})
                continue
        lig = prep_ligand(smi, wd, h)
        if lig is None:
            out_rows.append({"row": i, "key": key, "smiles": smi, "score": None})
            continue
        try:
            out_rows.append({"row": i, "key": key, "smiles": smi,
                             "score": score_one(v, lig, out)})
        except Exception:  # noqa: BLE001
            out_rows.append({"row": i, "key": key, "smiles": smi, "score": None})
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("refs", "pool"), required=True)
    ap.add_argument("--metrics", default="testgen_qed75/metrics_t0.0.json")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="gen_scores_125.json")
    a = ap.parse_args()

    refs = json.load(open(DOCK / "reference_docking.json"))
    jobs = []
    for i_s, rec in refs.items():
        i = int(i_s)
        if rec.get("status") != "ok" or not rec.get("box_size"):
            continue
        box = [*rec["box_center"], *rec["box_size"]]
        if a.mode == "refs":
            jobs.append((i, rec["key"], box))
        else:
            met = json.load(open(W / a.metrics))["matched"]["per_pocket"]
            seen, smis = set(), []
            for s in met.get(str(i), {}).get("canon", []):
                if s in seen:
                    continue
                seen.add(s)
                smis.append(s)
                if len(smis) >= a.limit:
                    break
            jobs.append((i, rec["key"], box, smis))
    print(f"{len(jobs)} pockets to process ({a.mode})", flush=True)

    results = []
    fn = work_refs if a.mode == "refs" else work_pool
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, r in enumerate(ex.map(fn, jobs)):
            results.extend(r if isinstance(r, list) else [r])
            if (k + 1) % 5 == 0:
                ok = sum(1 for x in results if x.get("score") is not None)
                print(f"{k+1}/{len(jobs)} pockets, {ok} molecules scored", flush=True)
    json.dump(results, open(DOCK / a.out, "w"), indent=1)
    sc = [r["score"] for r in results if r.get("score") is not None]
    print(f"scored {len(sc)}/{len(results)} | mean {np.mean(sc):.3f}" if sc else "none scored")


if __name__ == "__main__":
    main()

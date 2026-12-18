"""Build receptors + docking boxes for the 47 official test pockets, then dock the reference ligand.

Receptor: obabel pdb -> pdbqt, rigid (-xr). Box: centroid + extent of the reference ligand SDF,
padded and with a minimum edge. Reference docking gives the per-pocket baseline needed for the
paper's High Affinity metric (fraction of generated molecules better than the ground truth).
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10")
# the local copy is incomplete; these two hold the remaining official test pockets
ROOTS = [ROOT,
         Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
         Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]
CSV = Path("/root/autodl-tmp/work/official/PAMol/data/final_filtered_test.csv")
OUT = Path("/root/autodl-tmp/work/docking")
OUT.mkdir(parents=True, exist_ok=True)
PAD = 5.0
MIN_EDGE = 20.0
EXH = 8


def locate(rel_path):
    """find (pdb, sdf) for an official test row across the available dataset copies"""
    for root in ROOTS:
        pdb = root / rel_path
        if not pdb.exists():
            continue
        stem = pdb.name.replace("_pocket10.pdb", "")
        for cand in (pdb.parent / f"{stem}.sdf", pdb.with_suffix(".sdf")):
            if cand.exists():
                return pdb, cand
    return None, None


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def box_from_sdf(sdf):
    mol = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=False)
    if mol is None:
        return None, None
    conf = mol.GetConformer()
    xyz = np.array([[conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y, conf.GetAtomPosition(a).z]
                    for a in range(mol.GetNumAtoms())])
    center = xyz.mean(0)
    size = np.maximum(xyz.max(0) - xyz.min(0) + 2 * PAD, MIN_EDGE)
    return center, size


def main():
    rows = list(csv.DictReader(open(CSV)))
    report = {}
    for i, r in enumerate(rows):
        key = Path(r["pdb_path"]).parts[0]
        pdb, sdf = locate(r["pdb_path"])
        rec = {"key": key, "row": i}
        if pdb is None:
            rec["status"] = "missing_input"
            report[i] = rec
            print(i, key, "MISSING", flush=True)
            continue

        d = OUT / f"{i:02d}_{key}"
        d.mkdir(parents=True, exist_ok=True)
        boxf = d / "box.json"
        existing = d / "reference_out.pdbqt"
        if existing.exists():
            score = None
            for line in existing.read_text(errors="replace").splitlines():
                if line.startswith("REMARK VINA RESULT"):
                    score = float(line.split()[3])
                    break
            if boxf.exists():
                box = json.loads(boxf.read_text())
                center, size = box["center"], box["size"]
            else:
                c, s = box_from_sdf(sdf)
                center = None if c is None else [round(float(x), 3) for x in c]
                size = None if s is None else [round(float(x), 1) for x in s]
                if center is not None:
                    boxf.write_text(json.dumps({"center": center, "size": size}))
            rec.update(status="ok" if score is not None else "vina_failed", ref_vina=score,
                       box_center=center, box_size=size, cached=True)
            report[i] = rec
            print(i, key, "ref_vina", score, "(cached)", flush=True)
            continue
        rec_qt = d / "receptor.pdbqt"
        if not rec_qt.exists():
            p = sh(["obabel", "-i", "pdb", str(pdb), "-o", "pdbqt", "-O", str(rec_qt), "-xr"])
            if not rec_qt.exists() or rec_qt.stat().st_size < 1000:
                rec.update(status="receptor_failed", err=p.stderr[-400:])
                report[i] = rec
                print(i, key, "REC FAIL", flush=True)
                continue

        center, size = box_from_sdf(sdf)
        if center is None:
            rec["status"] = "sdf_unreadable"
            report[i] = rec
            print(i, key, "SDF FAIL", flush=True)
            continue
        boxf.write_text(json.dumps({"center": [round(float(x), 3) for x in center],
                                    "size": [round(float(x), 1) for x in size]}))

        lig_qt = d / "reference.pdbqt"
        if not lig_qt.exists():
            p = sh(["obabel", "-i", "sdf", str(sdf), "-o", "pdbqt", "-O", str(lig_qt)])
            if not lig_qt.exists():
                rec.update(status="ligand_pdbqt_failed", err=p.stderr[-400:])
                report[i] = rec
                continue

        out_qt = d / "reference_out.pdbqt"
        vina = sh([
            "vina", "--receptor", str(rec_qt), "--ligand", str(lig_qt),
            "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}",
            "--center_z", f"{center[2]:.3f}",
            "--size_x", f"{size[0]:.1f}", "--size_y", f"{size[1]:.1f}", "--size_z", f"{size[2]:.1f}",
            "--exhaustiveness", str(EXH), "--cpu", "1", "--seed", "0",
            "--out", str(out_qt),
        ])
        score = None
        if out_qt.exists():
            for line in out_qt.read_text(errors="replace").splitlines():
                if line.startswith("REMARK VINA RESULT"):
                    score = float(line.split()[3])
                    break
        rec.update(status="ok" if score is not None else "vina_failed",
                   ref_vina=score, box_center=[round(float(x), 3) for x in center],
                   box_size=[round(float(x), 1) for x in size], stderr=vina.stderr[-300:] if score is None else None)
        report[i] = rec
        print(i, key, "ref_vina", score, flush=True)

    (OUT / "reference_docking.json").write_text(json.dumps(report, indent=1))
    ok = [v["ref_vina"] for v in report.values() if v.get("ref_vina") is not None]
    print(f"\ndocked references: {len(ok)}/{len(rows)} | mean {np.mean(ok):.3f} "
          f"median {np.median(ok):.3f} min {np.min(ok):.3f} max {np.max(ok):.3f}")


if __name__ == "__main__":
    main()

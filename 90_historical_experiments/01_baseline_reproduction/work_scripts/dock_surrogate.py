"""Dock the surrogate-training molecules (one vina per molecule, small pool)."""
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
ROOT = Path("/root/autodl-tmp/work/surrogate")
EXH = 8


def dock(job):
    d, smi, box = job
    d = Path(d)
    if not smi:
        return None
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
    h = hashlib.md5(smi.encode()).hexdigest()[:12]
    sdf = d / f"{h}.sdf"
    pdbqt = d / f"{h}.pdbqt"
    out = d / f"{h}_out.pdbqt"
    if not out.exists():
        Chem.MolToMolFile(m, str(sdf))
        p = subprocess.run(["obabel", "-i", "sdf", str(sdf), "-o", "pdbqt", "-O", str(pdbqt)],
                           capture_output=True, text=True)
        if not pdbqt.exists():
            return None
        cx, cy, cz, sx, sy, sz = box
        subprocess.run(["vina", "--receptor", str(d / "receptor.pdbqt"), "--ligand", str(pdbqt),
                        "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
                        "--size_x", f"{sx:.1f}", "--size_y", f"{sy:.1f}", "--size_z", f"{sz:.1f}",
                        "--exhaustiveness", str(EXH), "--cpu", "1", "--seed", "0", "--out", str(out)],
                       capture_output=True, text=True)
    score = None
    if out.exists():
        for line in out.read_text(errors="replace").splitlines():
            if line.startswith("REMARK VINA RESULT"):
                score = float(line.split()[3])
                break
    return {"dir": str(d), "smiles": smi, "vina": score}


def main():
    jobs = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        smf = d / "smiles.json"
        mf = d / "meta.json"
        if not (smf.exists() and mf.exists()):
            continue
        meta = json.loads(mf.read_text())
        box = meta["box"]
        smis = json.loads(smf.read_text())
        for s in smis[:20]:
            jobs.append((str(d), s, box))
    print(f"{len(jobs)} dockings", flush=True)
    res = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for i, r in enumerate(ex.map(dock, jobs)):
            if r:
                res.append(r)
            if (i + 1) % 32 == 0:
                print(f"{i+1}/{len(jobs)}", flush=True)
    Path(ROOT / "surrogate_dock.json").write_text(json.dumps(res, indent=1))
    sc = [r["vina"] for r in res if r["vina"] is not None]
    print(f"scored {len(sc)}/{len(jobs)} | mean {np.mean(sc):.3f}" if sc else "none scored")


if __name__ == "__main__":
    main()

"""Prepare the dev-set assets the protocol needs beyond the split itself.

  * dev_real_latents.npy : official DDC latents of the dev pockets' real ligands (for the latent MMD)
  * dev_ref_size.json    : {pocket_row: reference ligand heavy-atom count} (for condition matching)
  * dev_docking/index.json (optional, --dock): build receptor + box + dock the reference ligand for
    each dev pocket, using exactly the same protocol as the test-side runs.

Never touches the official 47 test pockets.
"""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
OUT = W / "dev_split"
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


def main():
    split = json.load(open(OUT / "dev_split.json"))
    dev = set(split["dev_pockets"])
    rows = list(csv.DictReader(open(W / "official_space/train_rows.csv")))
    lat = np.load(W / "official_space/train_latents.npy").reshape(-1, 512)

    dev_idx = [i for i, r in enumerate(rows) if r["pdb_path"].split("/")[0] in dev]
    print(f"dev pockets {len(dev)} | dev rows {len(dev_idx)}")
    np.save(OUT / "dev_real_latents.npy", lat[dev_idx].astype(np.float32))

    ref = {}
    for i in dev_idx:
        m = Chem.MolFromSmiles(rows[i]["smiles"])
        if m is not None:
            ref[str(i)] = int(m.GetNumHeavyAtoms())
    (OUT / "dev_ref_size.json").write_text(json.dumps(ref, indent=1))
    print(f"wrote {len(ref)} reference sizes")

    # quick-validation subset: the first N dev pockets, in the same order the trainer uses
    import os
    nq = int(os.environ.get("QUICK_POCKETS", "16"))
    quick = split["dev_pockets"][:nq]
    qrows = [i for i in dev_idx if rows[i]["pdb_path"].split("/")[0] in set(quick)]
    by_pocket = {}
    for i in qrows:
        by_pocket.setdefault(rows[i]["pdb_path"].split("/")[0], []).append(i)
    qidx = [i for k in quick for i in by_pocket.get(k, [])]
    np.save(OUT / "dev_quick_real_latents.npy", lat[qidx].astype(np.float32))
    (OUT / "dev_quick_ref_size.json").write_text(json.dumps(
        {str(i): ref[str(i)] for i in qidx if str(i) in ref}, indent=1))
    print(f"quick subset: {len(quick)} pockets, {len(qidx)} real ligands")

    if "--dock" not in __import__("sys").argv:
        print("skip docking (pass --dock to build receptors + reference scores)")
        return

    ddir = W / "dev_docking"
    ddir.mkdir(parents=True, exist_ok=True)
    index = {}
    for k, i in enumerate(dev_idx):
        pdb, sdf = locate(rows[i]["pdb_path"])
        if pdb is None:
            continue
        d = ddir / f"{i:06d}"
        d.mkdir(exist_ok=True)
        rec = d / "receptor.pdbqt"
        if not rec.exists():
            subprocess.run(["obabel", "-i", "pdb", str(pdb), "-o", "pdbqt", "-O", str(rec), "-xr"],
                           capture_output=True, text=True)
        m = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=False)
        if not rec.exists() or m is None:
            continue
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
            continue
        out = d / "reference_out.pdbqt"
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
        if score is not None:
            index[str(i)] = {"receptor_pdbqt": str(rec), "box": [*center.tolist(), *size.tolist()],
                             "ref_vina": score}
        if (k + 1) % 20 == 0:
            print(f"{k+1}/{len(dev_idx)} pockets prepared", flush=True)
    (ddir / "index.json").write_text(json.dumps(index, indent=1))
    print(f"dev receptors ready: {len(index)}")


if __name__ == "__main__":
    main()

"""Build a docking-labelled training set on TRAINING pockets, for a learned affinity selector.

For 16 training pockets (never the 47 test ones):
  * leave-one-pocket-out retrieval of conditions from other training pockets (QED>=0.6 prior),
  * generate molecules with the frozen official generator,
  * build the receptor and dock 20 molecules per pocket with the same protocol as the test run.
Output: surrogate_train.json  [{row, key, smiles, vina}]
"""
import csv
import json
import subprocess
from pathlib import Path
import sys

import numpy as np
import torch

REPO = "/root/autodl-tmp/work/official/PAMol"
sys.path.insert(0, REPO)
from models.Generator import C_Generator  # noqa: E402

CK = f"{REPO}/storage/cross_dock/mol_cross"
WORK = Path("/root/autodl-tmp/work")
AD = WORK / "adapter_data"
INV = WORK / "inversion"
OUT = WORK / "surrogate"
OUT.mkdir(parents=True, exist_ok=True)

ROOTS = [Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10"),
         Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
         Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]
N_POCKETS = 16
PER_POCKET = 20
K = 8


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
    rows = list(csv.DictReader(open(WORK / "official_space/train_rows.csv")))
    data = np.load(AD / "train.npz")
    pocket = data["pocket"].astype(np.float32)
    keys = [r["pdb_path"].split("/")[0] for r in rows]

    # candidate pockets: have files, feature row present
    chosen, seen = [], set()
    for i, r in enumerate(rows):
        k = keys[i]
        if k in seen:
            continue
        pdb, sdf = locate(r["pdb_path"])
        if pdb is None:
            continue
        seen.add(k)
        chosen.append((i, k, pdb, sdf))
        if len(chosen) == N_POCKETS:
            break
    print(f"selected {len(chosen)} training pockets", flush=True)

    # library filter as in the test-time prior
    from rdkit import Chem, RDLogger
    from rdkit.Chem import QED, Descriptors
    RDLogger.DisableLog("rdApp.*")
    allowed = np.zeros(len(rows), dtype=bool)
    for j, r in enumerate(rows):
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        allowed[j] = QED.qed(m) >= 0.6 and -0.4 <= Descriptors.MolLogP(m) <= 5.6
    print(f"library allows {allowed.sum()}/{len(rows)}", flush=True)

    mu, sd = pocket.mean(0), pocket.std(0) + 1e-6
    x = (pocket - mu) / sd
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    c_star = np.load(INV / "c_star_train.npy", mmap_mode="r")

    g = C_Generator.load(f"{CK}/2000_generator.pth").cuda().eval()
    records = []
    for idx, (i, key, pdb, sdf) in enumerate(chosen):
        sim = xn[i] @ xn.T
        order = np.argsort(-sim)
        picked, seen_k = [], set()
        for j in order:
            if not allowed[j] or keys[j] == key or keys[j] in seen_k:
                continue
            seen_k.add(keys[j])
            picked.append(int(j))
            if len(picked) == K:
                break
        cond = torch.from_numpy(np.asarray(c_star[picked], dtype=np.float32)).cuda()

        # receptor + box from the reference ligand
        d = OUT / f"{idx:02d}_{key}"
        d.mkdir(parents=True, exist_ok=True)
        rec = d / "receptor.pdbqt"
        if not rec.exists():
            subprocess.run(["obabel", "-i", "pdb", str(pdb), "-o", "pdbqt", "-O", str(rec), "-xr"],
                           capture_output=True, text=True)
        m = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=False)
        if rec.exists() and m is not None:
            conf = m.GetConformer()
            xyz = np.array([[conf.GetAtomPosition(a).x, conf.GetAtomPosition(a).y,
                             conf.GetAtomPosition(a).z] for a in range(m.GetNumAtoms())])
            center = xyz.mean(0)
            size = np.maximum(xyz.max(0) - xyz.min(0) + 10.0, 20.0)
        else:
            continue

        per = max(1, PER_POCKET // len(cond))
        lats = []
        with torch.no_grad():
            for c in cond:
                ct = c.view(1, 512).repeat(per, 1)
                z = torch.randn(per, 512, device="cuda") * 0.6
                lats.append(g.model(torch.cat([z, ct], 1)).cpu().numpy())
        lat = np.concatenate(lats)[:PER_POCKET]
        np.save(d / "latents.npy", lat)
        json.dump({"row": i, "key": key, "conditions": picked,
                   "box": [*[round(float(v), 3) for v in center], *[round(float(v), 1) for v in size]]},
                  open(d / "meta.json", "w"))
        print(f"{idx} {key}: {len(lat)} latents, box ready", flush=True)

    print("generation done; docking is a separate step", flush=True)


if __name__ == "__main__":
    main()

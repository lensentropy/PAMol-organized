"""DrugCLIP pocket-ligand score for arbitrary SMILES against a pocket10 PDB.

Reuses the verified export pipeline (weights + dictionaries + encoder) but accepts our generated
molecules: each SMILES is embedded once to give the 3D conformer the encoder expects.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
TOOLS = Path("/root/autodl-tmp/PAMol_V14_V20_Sequential/drugclip_tools/export_embeddings.py")


def load_module():
    spec = importlib.util.spec_from_file_location("dc_export", str(TOOLS))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dc_export"] = mod
    spec.loader.exec_module(mod)
    return mod


def mol_sample(smi, mid):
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
    m = Chem.RemoveHs(m)
    xyz0 = m.GetConformer().GetPositions().astype(np.float32)
    xyz = xyz0 - xyz0.mean(axis=0)
    atoms = [a.GetSymbol() for a in m.GetAtoms()]
    return (mid, atoms, xyz, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="json [{row, key, smiles}]")
    ap.add_argument("--pockets", required=True, help="json {key: pdb_path}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    mod = load_module()
    model, md, pd = mod.load_model()

    pairs = json.loads(Path(args.pairs).read_text())
    pockets = json.loads(Path(args.pockets).read_text())

    # pocket features once per pocket key
    pocket_emb = {}
    for key, pdb in pockets.items():
        row = {"pdb_path": pdb}
        try:
            atoms_p, xyz_p = mod.pocket(row, 0)
            xyz_p = np.asarray(xyz_p, dtype=np.float32)
            samp = (0, atoms_p, xyz_p - xyz_p.mean(axis=0), None)
        except Exception as exc:  # noqa: BLE001
            print(f"pocket {key} failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            continue
        with torch.no_grad():
            e = mod.encode([samp], model.pocket_model, model.pocket_project, pd)
        v = e[0] if isinstance(e, tuple) else e
        v = torch.as_tensor(v).float().reshape(-1)
        pocket_emb[key] = (v / (v.norm() + 1e-9)).cpu().numpy()
        print(f"pocket {key}: dim {pocket_emb[key].shape[0]}", flush=True)

    out = []
    buf, ids = [], []

    def flush():
        nonlocal buf, ids
        if not buf:
            return
        with torch.no_grad():
            e = mod.encode(buf, model.mol_model, model.mol_project, md)
        v = e[0] if isinstance(e, tuple) else e
        v = torch.as_tensor(v).float()
        v = v / (v.norm(dim=1, keepdim=True) + 1e-9)
        v = v.cpu().numpy()
        for k, (rid, smi, key) in enumerate(ids):
            pe = pocket_emb.get(key)
            out.append({"row": rid, "key": key, "smiles": smi,
                        "score": float(v[k] @ pe) if pe is not None else None})
        buf, ids = [], []

    for p in pairs:
        s = mol_sample(p["smiles"], len(buf))
        if s is None:
            out.append({"row": p["row"], "key": p["key"], "smiles": p["smiles"], "score": None})
            continue
        buf.append(s)
        ids.append((p["row"], p["smiles"], p["key"]))
        if len(buf) >= args.batch:
            flush()
            print(f"{len(out)}/{len(pairs)}", flush=True)
    flush()

    Path(args.out).write_text(json.dumps(out, indent=1))
    sc = [x["score"] for x in out if x["score"] is not None]
    print(f"scored {len(sc)}/{len(out)} | mean {np.mean(sc):.4f} | "
          f"min {np.min(sc):.4f} max {np.max(sc):.4f}")


if __name__ == "__main__":
    main()

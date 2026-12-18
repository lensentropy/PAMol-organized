"""Prepare pdbqt ligands + a job manifest for the pools that have no dock.json yet.

Runs on the AutoDL box that holds the pools (nmb1). The docking itself happens on
BSCC A8; this script only does the CPU-light 3D embedding + SDF->PDBQT conversion
and writes a portable bundle:

    python prep_undocked.py --fm /root/autodl-tmp/work/fm --out /root/autodl-tmp/dockundocked --limit 30 --workers 64

Outputs (inside --out):
    jobs_undocked.jsonl   one line per docking task
    ligands/<md5>.pdbqt   unique ligands (deduped across pools)
    receptors/            symlink-free copy of the 47 receptor pdbqt files
    meta.json             counts + the pools covered
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

EMBED_TIMEOUT = 45  # seconds per molecule; big/flexible molecules can hang RDKit


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def embed_to_pdbqt(args):
    """Embed one SMILES and convert to pdbqt. Any RDKit/obabel failure -> None."""
    smi, dest = args
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(EMBED_TIMEOUT)
    try:
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            return None
        if m.GetNumHeavyAtoms() > 60:
            return None
        m = Chem.AddHs(m)
        if AllChem.EmbedMolecule(m, randomSeed=42, useRandomCoords=True) != 0:
            return None
        try:
            AllChem.MMFFOptimizeMolecule(m, maxIters=150)
        except Exception:
            pass
        tmp = dest + ".sdf"
        Chem.MolToMolFile(m, tmp)
        subprocess.run(["obabel", "-i", "sdf", tmp, "-o", "pdbqt", "-O", dest],
                       capture_output=True, text=True, timeout=60)
        if os.path.exists(tmp):
            os.remove(tmp)
        return dest if os.path.exists(dest) else None
    except Exception:
        return None
    finally:
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", default="/root/autodl-tmp/work/fm")
    ap.add_argument("--out", default="/root/autodl-tmp/dockundocked")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--tag", default="local")
    ap.add_argument("--manifest-only", action="store_true",
                    help="skip embedding; build jobs_undocked.jsonl from ligands already on disk")
    args = ap.parse_args()

    fm = Path(args.fm)
    out = Path(args.out)
    (out / "ligands").mkdir(parents=True, exist_ok=True)
    (out / "receptors").mkdir(parents=True, exist_ok=True)

    # pocket -> receptor / box, taken from the already-staged local manifest
    pocket_map = {}
    with open(fm / "offload" / "jobs_local.jsonl", encoding="utf-8") as fh:
        for line in fh:
            j = json.loads(line)
            pocket_map.setdefault(str(j["pocket"]), {
                "receptor": os.path.basename(j["receptor"]),
                "center": j["center"],
                "size": j["size"],
            })
    print("pockets mapped:", len(pocket_map))

    for rec in {v["receptor"] for v in pocket_map.values()}:
        src = fm / "offload" / "receptors" / rec
        if src.exists() and not (out / "receptors" / rec).exists():
            shutil.copy2(src, out / "receptors" / rec)

    pools = []
    for d in sorted((fm / "pools").iterdir()):
        if not d.is_dir() or (d / "dock.json").exists():
            continue
        p = d / "smiles.json"
        if not p.exists():
            continue
        smiles = json.loads(p.read_text())
        if not smiles:
            continue
        ids = np.load(d / "pocket_index.npy")
        tasks, seen = [], set()
        for pid in np.unique(ids):
            row = str(int(pid))
            if row not in pocket_map:
                continue
            n = 0
            for i in np.flatnonzero(ids == pid):
                s = smiles[i] if i < len(smiles) else None
                if not s:
                    continue
                tasks.append((s, row))
                n += 1
                if n >= args.limit:
                    break
        if tasks:
            pools.append((d.name, tasks, len(np.unique(ids))))
    print("undocked pools:", [(p[0], len(p[1])) for p in pools])

    # dedup ligands globally by smiles hash
    uniq, order = {}, []
    for name, tasks, _ in pools:
        for smi, row in tasks:
            h = hashlib.md5(smi.encode()).hexdigest()[:12]
            if h not in uniq:
                uniq[h] = smi
                order.append((h, smi))
    todo = [(smi, str(out / "ligands" / (h + ".pdbqt"))) for h, smi in order
            if not os.path.exists(out / "ligands" / (h + ".pdbqt"))]
    print(f"unique ligands={len(uniq)} to embed={len(todo)} workers={args.workers}", flush=True)

    done = 0
    if not args.manifest_only:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(embed_to_pdbqt, todo, chunksize=1):
                done += 1
                if r and done % 200 == 0:
                    print(f"  embedded {done}/{len(todo)}", flush=True)
    have = {f.stem for f in (out / "ligands").glob("*.pdbqt")}
    print("ligands on disk:", len(have))

    jobs = 0
    with open(out / "jobs_undocked.jsonl", "w", encoding="utf-8") as fh:
        for name, tasks, npockets in pools:
            for smi, row in tasks:
                h = hashlib.md5(smi.encode()).hexdigest()[:12]
                if h not in have:
                    continue
                pm = pocket_map[row]
                fh.write(json.dumps({
                    "pool": name,
                    "pocket": row,
                    "key": "",
                    "smiles": smi,
                    "receptor": "receptors/" + pm["receptor"],
                    "ligand": f"ligands/{h}.pdbqt",
                    "out": f"out/und_{jobs:06d}.pdbqt",
                    "center": pm["center"],
                    "size": pm["size"],
                    "exh": 8,
                    "tag": args.tag,
                }) + "\n")
                jobs += 1
    meta = {"pools": [p[0] for p in pools], "jobs": jobs, "ligands": len(have),
            "limit_per_pocket": args.limit}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    raise SystemExit(main())

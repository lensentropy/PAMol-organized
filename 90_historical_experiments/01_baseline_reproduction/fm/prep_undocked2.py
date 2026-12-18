"""Prepare pdbqt ligands for pools without dock.json — subprocess-isolated version.

Each molecule is embedded in its own `embed_one.py` process with a hard timeout,
so one pathological SMILES cannot stall the whole run (the ProcessPoolExecutor
version deadlocked inside RDKit's C code, where signal.alarm cannot fire).

    python prep_undocked2.py --fm /root/autodl-tmp/work/fm \
        --out /root/autodl-tmp/dockundocked --limit 30 --workers 64 [--manifest-only]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", default="/root/autodl-tmp/work/fm")
    ap.add_argument("--out", default="/root/autodl-tmp/dockundocked")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--tag", default="local")
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()

    fm, out = Path(args.fm), Path(args.out)
    (out / "ligands").mkdir(parents=True, exist_ok=True)
    (out / "receptors").mkdir(parents=True, exist_ok=True)

    pocket_map = {}
    with open(fm / "offload" / "jobs_local.jsonl", encoding="utf-8") as fh:
        for line in fh:
            j = json.loads(line)
            pocket_map.setdefault(str(j["pocket"]), {
                "receptor": os.path.basename(j["receptor"]),
                "center": j["center"], "size": j["size"],
            })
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
        tasks = []
        for pid in np.unique(ids):
            row = str(int(pid))
            if row not in pocket_map:
                continue
            n = 0
            for i in np.flatnonzero(ids == pid):
                s = smiles[i] if i < len(smiles) else None
                if s:
                    tasks.append((s, row))
                    n += 1
                    if n >= args.limit:
                        break
        if tasks:
            pools.append((d.name, tasks))
    print("pools:", len(pools), "jobs:", sum(len(t) for _, t in pools), flush=True)

    uniq, order = {}, []
    for name, tasks in pools:
        for smi, _row in tasks:
            h = hashlib.md5(smi.encode()).hexdigest()[:12]
            if h not in uniq:
                uniq[h] = smi
                order.append((h, smi))
    todo = [(smi, str(out / "ligands" / (h + ".pdbqt"))) for h, smi in order
            if not os.path.exists(out / "ligands" / (h + ".pdbqt"))]
    # Many decoded molecules are invalid SMILES (40% across the point-head pools).
    # Parse them here once — invalid ones can never be docked, so do not pay a
    # subprocess (and a 5 s RDKit import) for each of them.
    from rdkit import Chem as _Chem

    before = len(todo)
    todo = [(smi, dest) for smi, dest in todo
            if (lambda m: m is not None and m.GetNumHeavyAtoms() <= 60)(_Chem.MolFromSmiles(smi) if smi else None)]
    print(f"unique={len(uniq)} remaining={len(todo)} (skipped {before - len(todo)} invalid) "
          f"workers={args.workers}", flush=True)

    if todo and not args.manifest_only:
        t0 = time.time()
        done = [0]
        failed = [0]

        def run_one(item):
            smi, dest = item
            try:
                r = subprocess.run([sys.executable, str(HERE / "embed_one.py"), smi, dest],
                                   timeout=args.timeout, capture_output=True)
                rc = r.returncode
                if rc != 0 and failed[0] < 3:
                    print("FAILED", repr(smi[:40]), "rc", rc,
                          "stderr", r.stderr[-400:], flush=True)
            except subprocess.TimeoutExpired:
                rc = 1
            done[0] += 1
            if rc != 0:
                failed[0] += 1
            if done[0] % 500 == 0:
                print(f"  {done[0]}/{len(todo)} done, failed={failed[0]}, "
                      f"{time.time() - t0:.0f}s", flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run_one, todo))
        print(f"embedding finished in {time.time() - t0:.0f}s, failed={failed[0]}", flush=True)

    have = {f.stem for f in (out / "ligands").glob("*.pdbqt")}
    print("ligands on disk:", len(have), flush=True)

    jobs = 0
    with open(out / "jobs_undocked.jsonl", "w", encoding="utf-8") as fh:
        for name, tasks in pools:
            for smi, row in tasks:
                h = hashlib.md5(smi.encode()).hexdigest()[:12]
                if h not in have:
                    continue
                pm = pocket_map[row]
                fh.write(json.dumps({
                    "pool": name, "pocket": row, "key": "", "smiles": smi,
                    "receptor": "receptors/" + pm["receptor"],
                    "ligand": f"ligands/{h}.pdbqt",
                    "out": f"out/und_{jobs:06d}.pdbqt",
                    "center": pm["center"], "size": pm["size"],
                    "exh": 8, "tag": args.tag,
                }) + "\n")
                jobs += 1
    meta = {"pools": [p[0] for p in pools], "jobs": jobs, "ligands": len(have),
            "limit_per_pocket": args.limit}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    raise SystemExit(main())

"""Rescore the saved Vina 1.2.5 poses (they carry coordinates but no energy remark).

One Vina setup per pocket, then score() each existing *_out.pdbqt - cheap, no search.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from vina import Vina

W = Path("/root/autodl-tmp/work")
DOCK = W / "docking"


def work(job):
    i, key, box = job
    d = DOCK / f"{i:02d}_{key}"
    wd = d / "v125"
    poses = sorted(wd.glob("*_out.pdbqt")) if wd.exists() else []
    if not poses:
        return []
    v = Vina(sf_name="vina", cpu=1, seed=0, verbosity=0)
    v.set_receptor(str(d / "receptor.pdbqt"))
    cx, cy, cz, sx, sy, sz = box
    v.compute_vina_maps(center=[cx, cy, cz], box_size=[sx, sy, sz])
    out = []
    for p in poses:
        try:
            v.set_ligand_from_file(str(p))
            s = float(v.score()[0])
        except Exception:  # noqa: BLE001
            s = None
        out.append({"row": i, "key": key, "pose": p.name, "score": s})
    return out


def main():
    refs = json.load(open(DOCK / "reference_docking_125.json"))
    jobs = []
    for i_s, rec in refs.items():
        i = int(i_s)
        if rec.get("status") != "ok" or not rec.get("box_size"):
            continue
        jobs.append((i, rec["key"], [*rec["box_center"], *rec["box_size"]]))
    print(f"{len(jobs)} pockets", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=24) as ex:
        for k, r in enumerate(ex.map(work, jobs)):
            rows.extend(r)
            if (k + 1) % 10 == 0:
                ok = sum(1 for x in rows if x["score"] is not None)
                print(f"{k+1}/{len(jobs)} pockets, {len(rows)} poses, {ok} scored", flush=True)
    json.dump(rows, open(DOCK / "gen_scores_125_rescored.json", "w"), indent=1)
    sc = [r["score"] for r in rows if r["score"] is not None]
    print(f"rescored {len(sc)}/{len(rows)} | mean {np.mean(sc):.3f}" if sc else "none")


if __name__ == "__main__":
    main()

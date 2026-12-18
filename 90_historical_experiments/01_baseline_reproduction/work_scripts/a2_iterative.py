"""A2: iterative docking-guided latent search.

Loop
  1. take the current elite latents (top-k per pocket by the joint score of the *docked* candidates)
  2. perturb them in latent space (sigma x per-dimension scale), plus interpolation between elites
  3. decode (TF) and score with 2D descriptors
  4. dock a fixed budget per pocket (local Vina, cached) - this is the only real docking spend
  5. update the elite set from the new real scores

Every round is checkpointed so the loop can resume; the docking budget per round is fixed and equal
to the random baseline it is compared against.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")
PY_T = "/root/autodl-tmp/envs/pamol-4090/bin/python"
PY_D = "/root/autodl-tmp/envs/pamol-ddc/bin/python"


def load_scores(path):
    d = json.load(open(path))
    return {x["smiles"]: x["vina"] for x in d["per_ligand"] if x.get("vina") is not None}


def joint_score(items):
    """descriptor-only ranking (no docking): rings + HA + QED"""
    rs = np.array([x["rings"] for x in items], float)
    ha = np.array([x["ha"] for x in items], float)
    qs = np.array([x["qed"] for x in items], float)
    def z(a):
        return (a - a.mean()) / (a.std() or 1.0)
    return z(rs) + z(ha) + z(qs)


def round_dir(run, r):
    d = W / "a2" / run / f"round{r:02d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pilot")
    ap.add_argument("--pool", default=str(W / "dev_eval/pool40"))
    ap.add_argument("--dock", default=str(W / "dev_eval/pool40/dock_per_molecule.json"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--elite", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=200, help="new latents per round")
    ap.add_argument("--dock-budget", type=int, default=3, help="dockings per pocket per round")
    ap.add_argument("--sigmas", default="0.05,0.10,0.20,0.30")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-dock", type=int, default=0,
                    help="start from this many random docked molecules per pocket instead of all")
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    pool = Path(args.pool)
    lat = np.load(pool / "latents.npy").reshape(-1, 512)
    ids = np.load(pool / "pocket_index.npy")
    smiles = json.load(open(pool / "smiles.json"))
    scores = load_scores(args.dock)

    from rdkit import Chem, RDLogger
    from rdkit.Chem import QED, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    def describe(s):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            return None
        return {"smiles": s, "rings": rdMolDescriptors.CalcNumRings(m),
                "ha": m.GetNumHeavyAtoms(), "qed": QED.qed(m), "lat": None}

    # -------- initial elite from the docked pool
    elite = {}
    for pid in np.unique(ids):
        cand = [i for i in np.flatnonzero(ids == pid) if smiles[i] in scores]
        idx = cand
        if args.init_dock:
            idx = list(rng.choice(cand, size=min(args.init_dock, len(cand)), replace=False)) if cand else []
        items = []
        for i in idx:
            d = describe(smiles[i])
            if d:
                d["vina"] = scores[smiles[i]]
                d["lat"] = lat[i]
                items.append(d)
        if not items:
            continue
        items.sort(key=lambda x: x["vina"])
        elite[int(pid)] = items[: args.elite]
    print(f"initial elites: {sum(len(v) for v in elite.values())} over {len(elite)} pockets", flush=True)

    scale = float(lat.std(axis=0).mean())
    sigmas = [float(x) for x in args.sigmas.split(",")]
    summary = []

    for r in range(1, args.rounds + 1):
        rd = round_dir(args.run, r)
        sig = sigmas[(r - 1) % len(sigmas)]
        per_pocket = max(1, args.candidates // max(len(elite), 1))
        new_lat, new_ids = [], []
        for pid, items in elite.items():
            base = np.stack([it["lat"] for it in items])
            for _ in range(per_pocket):
                b = base[rng.randint(len(base))]
                z = rng.normal(0, sig * scale, size=512).astype(np.float32)
                v = b + z
                if len(base) > 1 and rng.rand() < 0.3:           # interpolation between elites
                    b2 = base[rng.randint(len(base))]
                    a = rng.rand()
                    v = a * b + (1 - a) * b2 + 0.5 * z
                new_lat.append(v)
                new_ids.append(pid)
        new_lat = np.stack(new_lat).astype(np.float32)
        new_ids = np.array(new_ids, dtype=np.int32)
        np.save(rd / "latents.npy", new_lat)
        np.save(rd / "pocket_index.npy", new_ids)
        print(f"round {r}: {len(new_lat)} candidates sigma={sig}", flush=True)

        cmd = [PY_D, str(W / "dev_validate.py"), "--dir", str(rd),
               "--real-latents", str(W / "dev_split/dev_quick_real_latents.npy"),
               "--ref-size", str(W / "dev_split/dev_quick_ref_size.json"),
               "--out", str(rd / "metrics.json")]
        subprocess.run(cmd, capture_output=True, text=True)
        smis = json.loads((rd / "smiles.json").read_text()) if (rd / "smiles.json").exists() else []
        met = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}

        # descriptor-only prefilter -> dock only the budget
        picked = {}
        for pid in np.unique(new_ids):
            idx = np.flatnonzero(new_ids == pid)
            items = []
            for i in idx:
                d = describe(smis[i]) if i < len(smis) else None
                if d:
                    d["index"] = int(i)
                    items.append(d)
            if not items:
                continue
            sc = joint_score(items)
            order = np.argsort(-sc)[: args.dock_budget]
            picked[int(pid)] = [items[j] for j in order]

        sel = rd / "selected"
        sel.mkdir(exist_ok=True)
        keep, pids = [], []
        for pid, items in picked.items():
            for it in items:
                keep.append(it["index"])
                pids.append(pid)
        np.save(sel / "latents.npy", new_lat[keep])
        np.save(sel / "pocket_index.npy", np.array(pids, dtype=np.int32))
        (sel / "smiles.json").write_text(json.dumps([smis[i] for i in keep]))
        print(f"round {r}: docking {len(keep)} selected", flush=True)

        subprocess.run([PY_T, str(W / "dock_dev_validate.py"), "--dir", str(sel),
                        "--index", str(W / "dev_docking/index.json"),
                        "--out", str(sel / "dock.json"), "--limit", "1", "--workers", "24"],
                       capture_output=True, text=True)
        subprocess.run([PY_T, str(W / "collect_dock_scores.py"), "--pool-dir", str(sel),
                        "--out", str(sel / "dock_per_molecule.json")], capture_output=True, text=True)
        newscores = load_scores(sel / "dock_per_molecule.json") if (sel / "dock_per_molecule.json").exists() else {}

        # update elites with anything better than the current worst elite
        improved = 0
        for pid, items in picked.items():
            for it in items:
                v = newscores.get(it["smiles"])
                if v is None:
                    continue
                cur = elite.get(pid, [])
                worst = max(x["vina"] for x in cur) if cur else 0
                if len(cur) < args.elite or v < worst:
                    it2 = dict(it)
                    it2["vina"] = v
                    it2["lat"] = new_lat[it["index"]]
                    cur.append(it2)
                    cur.sort(key=lambda x: x["vina"])
                    elite[pid] = cur[: args.elite]
                    improved += 1
        summary.append({"round": r, "sigma": sig, "candidates": int(len(new_lat)),
                        "docked": int(len(keep)), "improved": improved,
                        "validity": met.get("validity"), "qed": met.get("qed"),
                        "elite_best": {str(k): v[0]["vina"] for k, v in elite.items() if v}})
        (rd / "round.json").write_text(json.dumps(summary[-1], indent=1))
        print(f"round {r}: improved {improved} elites | best per pocket mean "
              f"{np.mean([v[0]['vina'] for v in elite.values() if v]):.3f}", flush=True)

    out = W / "a2" / args.run / "summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()

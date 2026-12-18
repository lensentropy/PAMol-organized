"""A1: candidate-pool size vs binding metrics on the dev pockets (paper qvina2.1 protocol).

Inputs
  dev_eval/pool200/            candidate latents + decoded SMILES + pocket index
  docking/devpool_qvina.json   real docking scores for the whole pool
  docking/drugclip_dev.json    DrugCLIP pocket-ligand cosine (optional)
  dev_docking/index.json       per-pocket reference Vina

Outputs
  * unfiltered generation metrics (mean over the whole docked pool) - the honest "generation" number
  * oracle@k and per-scorer top-k for k = 1, 3, 5, 10
  * pool-size curves: oracle@1, best-strategy@3 as the pool grows (50/100/200)
  * the number of dockings each strategy actually consumes
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")


def load_pool(pool_dir):
    ids = np.load(Path(pool_dir) / "pocket_index.npy")
    smis = json.load(open(Path(pool_dir) / "smiles.json"))
    lat = np.load(Path(pool_dir) / "latents.npy").reshape(-1, 512)
    items = []
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s) if s else None
        items.append({"idx": i, "row": int(ids[i]), "smiles": s,
                      "valid": m is not None,
                      "qed": QED.qed(m) if m else None,
                      "rings": rdMolDescriptors.CalcNumRings(m) if m else None,
                      "ha": m.GetNumHeavyAtoms() if m else None,
                      "lat": lat[i]})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-sizes", default="50,100,200")
    ap.add_argument("--pool-dir", default=str(W / "dev_eval/pool200"))
    ap.add_argument("--dock-json", default=str(W / "docking/devpool_qvina.json"))
    ap.add_argument("--dc-json", default=str(W / "docking/drugclip_dev.json"))
    args = ap.parse_args()

    items = load_pool(args.pool_dir)
    dock = json.load(open(args.dock_json))["per_ligand"]
    score = {}
    for d in dock:
        if d.get("vina") is not None:
            score[d["smiles"]] = d["vina"]

    dc = {}
    p = Path(args.dc_json)
    if p.exists():
        for r in json.load(open(p)):
            if r.get("score") is not None:
                dc[r["smiles"]] = r["score"]

    idx = json.loads((W / "dev_docking/index.json").read_text())
    ref = {int(k): v["ref_vina"] for k, v in idx.items()}

    by_row = defaultdict(list)
    for it in items:
        if it["valid"] and it["smiles"] in score:
            it["vina"] = score[it["smiles"]]
            it["dc"] = dc.get(it["smiles"])
            by_row[it["row"]].append(it)

    rows = [r for r in by_row if r in ref and len(by_row[r]) >= 20]
    n_dock = sum(len(by_row[r]) for r in rows)
    print(f"pockets {len(rows)} | docked molecules {n_dock} | "
          f"avg pool {np.mean([len(by_row[r]) for r in rows]):.0f}")

    allv = [it["vina"] for r in rows for it in by_row[r]]
    allq = [it["qed"] for r in rows for it in by_row[r]]
    allref = [ref[r] for r in rows for _ in by_row[r]]
    print(f"\nUNFILTERED (generation distribution): Vina {np.mean(allv):.3f} | "
          f"reference {np.mean(allref):.3f} | dVina {np.mean(allv) - np.mean(allref):+.3f} | "
          f"HighAff {np.mean([v < rr for v, rr in zip(allv, allref)]):.3f} | QED {np.mean(allq):.3f}")

    def pick(strategy, pool, k):
        if strategy == "random":
            order = list(range(len(pool)))
            rs = np.random.RandomState(0)
            rs.shuffle(order)
            return [pool[i] for i in order[:k]]
        if strategy == "qed":
            return sorted(pool, key=lambda x: -x["qed"])[:k]
        if strategy == "rings_ha":
            rs = np.array([x["rings"] for x in pool], float)
            ha = np.array([x["ha"] for x in pool], float)
            z = ((rs - rs.mean()) / (rs.std() or 1) + (ha - ha.mean()) / (ha.std() or 1))
            return [pool[i] for i in np.argsort(-z)[:k]]
        if strategy == "joint":
            rs = np.array([x["rings"] for x in pool], float)
            ha = np.array([x["ha"] for x in pool], float)
            dc = np.array([x.get("dc") if x.get("dc") is not None else np.nan for x in pool], float)
            qs = np.array([x["qed"] for x in pool], float)
            def z(a):
                m = ~np.isnan(a)
                out = np.zeros_like(a)
                if m.sum() > 1:
                    out[m] = (a[m] - a[m].mean()) / (a[m].std() or 1)
                return out
            score = z(rs) + z(ha) + z(dc) + z(qs)
            return [pool[i] for i in np.argsort(-score)[:k]]
        if strategy == "drugclip":
            cand = [x for x in pool if x.get("dc") is not None]
            return sorted(cand, key=lambda x: -x["dc"])[:k]
        if strategy == "oracle":
            return sorted(pool, key=lambda x: x["vina"])[:k]
        raise ValueError(strategy)

    strategies = ["random", "qed", "rings_ha", "drugclip", "joint", "oracle"]
    if not dc:
        strategies.remove("drugclip")

    print(f"\n{'strategy':>9} {'k':>3} {'Vina':>8} {'HighAff':>8} {'QED':>7} {'dockings':>9}")
    results = []
    for k in (1, 3, 5, 10):
        for s in strategies:
            vs, ha, qs, nd = [], [], [], 0
            for r in rows:
                sel = pick(s, by_row[r], k)
                if not sel:
                    continue
                v = np.array([x["vina"] for x in sel])
                vs.extend(v.tolist())
                ha.append(float(np.mean(v < ref[r])))
                qs.extend([x["qed"] for x in sel])
                nd += len(sel) if s != "oracle" else len(by_row[r])
            res = {"strategy": s, "k": k, "vina": float(np.mean(vs)),
                   "high_aff": float(np.mean(ha)), "qed": float(np.mean(qs)),
                   "dockings": nd}
            results.append(res)
            print(f"{s:>9} {k:>3} {res['vina']:8.3f} {res['high_aff']:8.3f} "
                  f"{res['qed']:7.3f} {nd:>9}")
        print()

    # pool-size curve
    print(f"{'pool':>5} {'oracle@1':>9} {'oracle@3':>9} {'rings_ha@3':>11} {'random@3':>9}")
    curve = []
    for N in [int(x) for x in args.pool_sizes.split(",")]:
        o1, o3, b3, r3 = [], [], [], []
        for r in rows:
            pool = by_row[r][:N]
            if len(pool) < N:
                continue
            o1.append(min(x["vina"] for x in pool) < ref[r])
            o3.append(np.mean([x["vina"] < ref[r] for x in sorted(pool, key=lambda x: x["vina"])[:3]]))
            b3.append(np.mean([x["vina"] < ref[r] for x in pick("rings_ha", pool, 3)]))
            r3.append(np.mean([x["vina"] < ref[r] for x in pick("random", pool, 3)]))
        curve.append({"pool": N, "oracle1": float(np.mean(o1)), "oracle3": float(np.mean(o3)),
                      "rings_ha3": float(np.mean(b3)), "random3": float(np.mean(r3))})
        print(f"{N:>5} {curve[-1]['oracle1']:9.3f} {curve[-1]['oracle3']:9.3f} "
              f"{curve[-1]['rings_ha3']:11.3f} {curve[-1]['random3']:9.3f}")

    json.dump({"results": results, "pool_curve": curve,
               "unfiltered": {"vina": float(np.mean(allv)), "ref": float(np.mean(allref)),
                              "high_aff": float(np.mean([v < rr for v, rr in zip(allv, allref)])),
                              "qed": float(np.mean(allq)), "n": len(allv)},
               "pockets": len(rows), "dockings": n_dock},
              open(W / "docking/a1_pool_analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()

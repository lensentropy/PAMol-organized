"""Analyse the cluster docking scores (scores.tsv) with the size-stratified protocol.

    python analyze_offload.py --scores scores.tsv --out analysis.json

Reference scoring comes from the same run (pool == "ref"), so HighAff is internally consistent.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
F = Path("/root/autodl-tmp/pamol_run_now/features")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", default="/root/autodl-tmp/work/fm/offload_analysis.json")
    ap.add_argument("--tol", type=int, default=2)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.scores), delimiter="\t"))
    ref = {}
    by_pool = defaultdict(list)
    for r in rows:
        try:
            v = float(r["vina"])
        except (KeyError, ValueError):
            continue
        m = Chem.MolFromSmiles(r["smiles"]) if r["smiles"] else None
        ha = m.GetNumHeavyAtoms() if m else 0
        rec = {"pocket": r["pocket"], "ha": ha, "vina": v, "smiles": r["smiles"]}
        if r["pool"] == "ref":
            ref[r["pocket"]] = v
        else:
            by_pool[r["pool"]].append(rec)
    print(f"references scored: {len(ref)}")

    def stats(items):
        if not items:
            return None
        v = np.array([x["vina"] for x in items])
        bet = [x["vina"] < ref[x["pocket"]] for x in items if x["pocket"] in ref]
        return {"n": len(items), "vina": round(float(v.mean()), 3),
                "high_aff": round(float(np.mean(bet)), 4) if bet else None,
                "ha_median": float(np.median([x["ha"] for x in items]))}

    out = {"references": {"n": len(ref), "vina": round(float(np.mean(list(ref.values()))), 3)},
           "pools": {}}
    for pool, items in by_pool.items():
        bins = {}
        for lo, hi in [(0, 12), (12, 15), (15, 18), (18, 22), (22, 99)]:
            bins[f"{lo}-{hi}"] = stats([x for x in items if lo <= x["ha"] < hi])
        matched = []
        # size-matched needs the reference HA per pocket, computed from the ref rows
        ref_ha = {}
        for r in rows:
            if r["pool"] == "ref" and r["smiles"]:
                m = Chem.MolFromSmiles(r["smiles"])
                if m:
                    ref_ha[r["pocket"]] = m.GetNumHeavyAtoms()
        for x in items:
            t = ref_ha.get(x["pocket"])
            if t and abs(x["ha"] - t) <= args.tol:
                matched.append(x)
        out["pools"][pool] = {"overall": stats(items), "by_ha": bins,
                              "size_matched": stats(matched)}
        o = out["pools"][pool]
        print(f"{pool:10s} n={o['overall']['n']:4d} ha={o['overall']['ha_median']:.0f} "
              f"vina={o['overall']['vina']:+.2f} high_aff={o['overall']['high_aff']} | "
              f"size-matched n={o['size_matched']['n'] if o['size_matched'] else 0} "
              f"vina={o['size_matched']['vina'] if o['size_matched'] else '-'} "
              f"high_aff={o['size_matched']['high_aff'] if o['size_matched'] else '-'}")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

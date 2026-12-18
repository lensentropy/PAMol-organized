"""V2 metrics under the paper protocol: joint-selected vs unfiltered generation."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")


def main():
    rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))
    refs = json.load(open(W / "docking/paper_protocol_47.json"))["per_row"]
    ref_by_row = {}
    for r in refs:
        if r.get("ref") is not None:
            ref_by_row[r["row"]] = (r["ref"], r["key"])

    sel = json.load(open(W / "docking/v2_final_qvina.json"))["per_ligand"]
    pairs = json.load(open(W / "docking/v2_final_pairs.json"))
    by_row = defaultdict(list)
    for p, s in zip(pairs, sel):
        if s.get("vina") is not None:
            by_row[p["row"]].append(s["vina"])

    gen, ref, better = [], [], []
    per = []
    for row, vs in by_row.items():
        if row not in ref_by_row:
            continue
        rv = ref_by_row[row][0]
        m = float(np.mean(vs))
        gen.append(m)
        ref.append(rv)
        better.append(float(np.mean(np.array(vs) < rv)))
        per.append({"row": row, "key": ref_by_row[row][1], "gen": m, "ref": rv,
                    "delta": m - rv, "better": float(np.mean(np.array(vs) < rv)), "n": len(vs)})

    macro_gen = float(np.mean(gen))
    macro_ref = float(np.mean(ref))
    v2 = {"macro_gen": macro_gen, "macro_ref": macro_ref, "delta": macro_gen - macro_ref,
          "high_aff": float(np.mean(better)), "pockets": len(per),
          "molecules": sum(p["n"] for p in per)}
    base = json.load(open(W / "docking/paper_protocol_47.json"))["macro"]
    base_ha = json.load(open(W / "docking/paper_protocol_47.json"))["high_aff_macro"]

    print(f"{'':>12} {'Vina':>8} {'ref':>8} {'dVina':>8} {'HighAff':>8}")
    print(f"{'unfiltered':>12} {base['gen']:8.3f} {base['ref']:8.3f} {base['delta']:+8.3f} {base_ha:8.3f}")
    print(f"{'V2 joint@3':>12} {v2['macro_gen']:8.3f} {v2['macro_ref']:8.3f} {v2['delta']:+8.3f} {v2['high_aff']:8.3f}")
    print(f"pairs {v2['pockets']} | molecules {v2['molecules']} | dockings 141")
    json.dump({"v2": v2, "unfiltered": {"gen": base["gen"], "ref": base["ref"],
                                        "delta": base["delta"], "high_aff": base_ha},
               "per_pocket": per},
              open(W / "pamol_results/V2_docking_guided/metrics/v2_paper_protocol.json", "w"), indent=1)


if __name__ == "__main__":
    main()

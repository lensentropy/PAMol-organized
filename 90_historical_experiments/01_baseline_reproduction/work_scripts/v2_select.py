"""Final V2 selection: joint score on the descriptor-prefiltered + DrugCLIP-scored candidates."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

W = Path("/root/autodl-tmp/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=str(W / "docking/v2_pairs_raw.json"))
    ap.add_argument("--dc", default=str(W / "docking/v2_drugclip.json"))
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--out", default=str(W / "docking/v2_final_pairs.json"))
    args = ap.parse_args()

    cand = json.loads(Path(args.cand).read_text())
    dc = {}
    for r in json.loads(Path(args.dc).read_text()):
        if r.get("score") is not None:
            dc[r["smiles"]] = r["score"]

    by = defaultdict(list)
    for c in cand:
        c["dc"] = dc.get(c["smiles"])
        by[c["row"]].append(c)

    selected = []
    for row, items in by.items():
        with_dc = [x for x in items if x["dc"] is not None]
        use = with_dc if len(with_dc) >= args.top else items
        def z(key):
            a = np.array([x[key] if x[key] is not None else np.nan for x in use], float)
            m = ~np.isnan(a)
            out = np.zeros_like(a)
            if m.sum() > 1:
                out[m] = (a[m] - a[m].mean()) / (a[m].std() or 1.0)
            return out
        sc = z("rings") + z("ha") + z("qed") + z("dc")
        order = np.argsort(-sc)[: args.top]
        for j in order:
            selected.append({"row": int(row), "key": use[j].get("key", str(row)),
                             "smiles": use[j]["smiles"],
                             "qed": use[j]["qed"], "rings": use[j]["rings"],
                             "ha": use[j]["ha"], "dc": use[j]["dc"]})
    Path(args.out).write_text(json.dumps(selected, indent=1))
    print(f"selected {len(selected)} over {len(by)} pockets")
    print(f"mean QED {np.mean([s['qed'] for s in selected]):.3f} | "
          f"mean DrugCLIP {np.mean([s['dc'] for s in selected if s['dc'] is not None]):.3f}")


if __name__ == "__main__":
    main()

"""Build hypergraph + sequence features for the independent test pockets (never used so far).

The 47 unused pockets of the official test split are the independent set: same distribution as the
paper's benchmark but never touched by generation, selection, early stopping or tuning.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOTS = [Path("/root/autodl-tmp/PAMol-full-local-20261117/crossdocked_pocket10"),
         Path("/root/autodl-fs/PAMol-full/data/crossdocked_pocket10"),
         Path("/root/autodl-tmp/pamol_run_now/data/crossdocked_pocket10")]
W = Path("/root/autodl-tmp/work")
REPO = W / "official/PAMol"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "HGNN"))   # the repo import is `utils.hypergraph_utils`


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="limit pockets (0 = all)")
    ap.add_argument("--out", default=str(W / "independent"))
    args = ap.parse_args()

    import torch
    from HGNN.ProteinDataset import create_hyperedge
    from HGNN.utils.hypergraph_utils import generate_G_from_H

    sp = torch.load("/root/autodl-tmp/data/official/split_by_name.pt", map_location="cpu")
    test = sp["test"]
    import csv
    used = {r["pdb_path"].split("/")[0] for r in
            csv.DictReader(open(REPO / "data/final_filtered_test.csv"))}
    dirs = {}
    for pdb, sdf in test:
        k = pdb.split("/")[0]
        if k not in used and k not in dirs:
            dirs[k] = (pdb, sdf)
    keys = sorted(dirs)
    if args.n:
        keys = keys[: args.n]
    print(f"independent pockets: {len(keys)}")

    out = Path(args.out)
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    meta = []
    for n, k in enumerate(keys):
        pdb_rel, sdf_rel = dirs[k]
        pdb = next((r / pdb_rel for r in ROOTS if (r / pdb_rel).exists()), None)
        sdf = next((r / sdf_rel for r in ROOTS if (r / sdf_rel).exists()), None)
        if pdb is None:
            meta.append({"key": k, "status": "pdb_missing"})
            continue
        try:
            H, X, S = create_hyperedge(str(pdb), cutoff=5, k=4)
            G = generate_G_from_H(H)
            if G.ndim == 1:
                G = G.reshape(G.shape[0], -1)
            np.savez_compressed(out / "graphs" / f"{k}.npz",
                                x=X.astype(np.float32), g=np.asarray(G, dtype=np.float32))
            meta.append({"key": k, "status": "ok", "n_res": int(X.shape[0]),
                         "x_dim": int(X.shape[1]), "g_shape": list(np.asarray(G).shape),
                         "pdb": str(pdb), "sdf": str(sdf) if sdf else None})
        except Exception as exc:  # noqa: BLE001
            meta.append({"key": k, "status": f"error: {type(exc).__name__}: {str(exc)[:120]}"})
        if (n + 1) % 10 == 0:
            print(f"{n+1}/{len(keys)} done", flush=True)

    (out / "build_meta.json").write_text(json.dumps(meta, indent=1))
    ok = sum(1 for m in meta if m["status"] == "ok")
    print(f"built {ok}/{len(keys)}")


if __name__ == "__main__":
    main()

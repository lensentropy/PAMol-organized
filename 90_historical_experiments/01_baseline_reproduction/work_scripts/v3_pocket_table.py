"""V3-1: pocket feature table and why some pockets are harder.

For each of the 47 test pairs: structural / physicochemical / similarity features and the outcome of
the paper-protocol evaluation. Then Pearson + Spearman between features and (HighAff, Vina, validity).
"""
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")
FEAT = Path("/root/autodl-tmp/pamol_run_now/features")


def main():
    test = np.load(W / "adapter_data/test.npz")
    ptr = test["pocket"].astype(np.float32)
    feat_row = test["feat_row"]
    geo = json.load(open(W / "adapter_data/geometry.json")) if (W / "adapter_data/geometry.json").exists() else {}
    rows = list(csv.DictReader(open(W / "official/PAMol/data/final_filtered_test.csv")))
    out = json.load(open(W / "docking/paper_protocol_47.json"))
    per = {p["row"]: p for p in out["per_row"]}

    # similarity to the training pocket pool (train features, excluding dev is unnecessary here:
    # this is a *descriptive* feature, not a selection signal)
    train = np.load(W / "adapter_data/train.npz")["pocket"].astype(np.float32)
    tn = train / (np.linalg.norm(train, axis=1, keepdims=True) + 1e-9)
    pn = ptr / (np.linalg.norm(ptr, axis=1, keepdims=True) + 1e-9)
    sim = pn @ tn.T

    gdir = FEAT / "hgnn_graphs/test"
    table = []
    for i, r in enumerate(rows):
        key = r["pdb_path"].split("/")[0]
        m = Chem.MolFromSmiles(r["smiles"])
        rec = {"row": i, "key": key,
               "feat_norm": float(np.linalg.norm(ptr[i])),
               "max_train_sim": float(sim[i].max()),
               "ref_ha": m.GetNumHeavyAtoms() if m else None,
               "ref_qed": float(QED.qed(m)) if m else None,
               "ref_logp": float(Descriptors.MolLogP(m)) if m else None}
        # pocket geometry / hypergraph
        g = (np.asarray(geo, dtype=object) if False else None)
        try:
            d = np.load(gdir / f"{int(feat_row[i]):06d}.npz")
            rec["n_res"] = int(d["x"].shape[0])
            rec["edge_density"] = float((d["g"] != 0).mean())
            rec["node_feat_mean"] = float(d["x"].mean())
        except Exception:  # noqa: BLE001
            rec["n_res"] = None
            rec["edge_density"] = None
            rec["node_feat_mean"] = None
        p = per.get(i, {})
        rec["gen_vina"] = p.get("macro")
        rec["ref_vina"] = p.get("ref")
        rec["high_aff"] = p.get("better")
        rec["delta"] = (p["macro"] - p["ref"]) if (p.get("macro") is not None and p.get("ref") is not None) else None
        table.append(rec)

    def corr(name, target):
        xs, ys = [], []
        for t in table:
            a, b = t.get(name), t.get(target)
            if a is None or b is None:
                continue
            xs.append(a)
            ys.append(b)
        if len(xs) < 8 or np.std(xs) == 0:
            return None, None, len(xs)
        from scipy.stats import pearsonr, spearmanr
        return float(pearsonr(xs, ys)[0]), float(spearmanr(xs, ys)[0]), len(xs)

    feats = ["feat_norm", "max_train_sim", "ref_ha", "ref_qed", "ref_logp",
             "n_res", "edge_density", "node_feat_mean"]
    print(f"{'feature':>16} {'vs HighAff (r / rho)':>24} {'vs gen Vina (r / rho)':>24}")
    res = {}
    for f in feats:
        p1, s1, n1 = corr(f, "high_aff")
        p2, s2, n2 = corr(f, "gen_vina")
        res[f] = {"high_aff": [p1, s1, n1], "gen_vina": [p2, s2, n2]}
        if p1 is not None:
            print(f"{f:>16} {p1:+22.3f} / {s1:+.3f} {p2:+22.3f} / {s2:+.3f}")

    # hardest / easiest pockets
    ok = [t for t in table if t.get("high_aff") is not None]
    ok.sort(key=lambda x: x["high_aff"])
    print(f"\nhardest 5 (HighAff): {[(t['key'][:18], round(t['high_aff'],2), round(t['gen_vina'],2)) for t in ok[:5]]}")
    print(f"easiest 5 (HighAff): {[(t['key'][:18], round(t['high_aff'],2), round(t['gen_vina'],2)) for t in ok[-5:]]}")

    (W / "pamol_results/V3_architecture_optimized/metrics/pocket_table.json").write_text(
        json.dumps({"table": table, "correlations": res}, indent=1))
    print("\nsaved pocket_table.json")


if __name__ == "__main__":
    main()

"""V2 multi-objective selection on dev, evaluated offline against the existing docked pool.

All variants are scored on the same 40 docked molecules per pocket (760 total), with the same
selection budget (3 per pocket), so no extra docking is needed and the comparison is exact.
Variants: weighted joint, MMR diversity, Pareto front, size/LogP constraints, MMR+Pareto.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
W = Path("/root/autodl-tmp/work")


def load_items():
    pool = W / "dev_eval/pool40"
    ids = np.load(pool / "pocket_index.npy")
    smis = json.load(open(pool / "smiles.json"))
    dock = {x["smiles"]: x["vina"] for x in
            json.load(open(pool / "dock_per_molecule.json"))["per_ligand"] if x.get("vina") is not None}
    dc = {}
    p = W / "docking/drugclip_dev40.json"
    if p.exists():
        for r in json.load(open(p)):
            if r.get("score") is not None:
                dc[r["smiles"]] = r["score"]
    by = defaultdict(list)
    for i, s in enumerate(smis):
        if not s or s not in dock:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        by[int(ids[i])].append({
            "smiles": s, "vina": dock[s], "dc": dc.get(s),
            "qed": QED.qed(m), "logp": Descriptors.MolLogP(m),
            "ha": m.GetNumHeavyAtoms(), "rings": rdMolDescriptors.CalcNumRings(m),
            "tpsa": Descriptors.TPSA(m), "fp": fp})
    return by


def zscore(items, key, invert=False):
    a = np.array([x[key] if x.get(key) is not None else np.nan for x in items], float)
    m = ~np.isnan(a)
    out = np.zeros_like(a)
    if m.sum() > 1:
        out[m] = (a[m] - a[m].mean()) / (a[m].std() or 1.0)
    return -out if invert else out


def pick_weighted(items, k, w):
    sc = (w.get("rings", 1) * zscore(items, "rings") + w.get("ha", 1) * zscore(items, "ha")
          + w.get("qed", 1) * zscore(items, "qed") + w.get("dc", 1) * zscore(items, "dc")
          - w.get("logp", 0) * np.abs(zscore(items, "logp")))
    return [items[i] for i in np.argsort(-sc)[:k]]


def pick_mmr(items, k, lam=0.5):
    sc = zscore(items, "rings") + zscore(items, "ha") + zscore(items, "qed") + zscore(items, "dc")
    order = list(np.argsort(-sc))
    chosen = []
    while order and len(chosen) < k:
        best, best_val = None, -1e9
        for i in order:
            rel = sc[i]
            red = 0.0
            if chosen:
                red = max(DataStructs.TanimotoSimilarity(items[i]["fp"], items[j]["fp"]) for j in chosen)
            val = (1 - lam) * rel - lam * red
            if val > best_val:
                best_val, best = val, i
        chosen.append(best)
        order.remove(best)
    return [items[i] for i in chosen]


def pick_pareto(items, k):
    """non-dominated on (vina better is unknown -> use descriptor proxies), then diversity pick"""
    # objectives to maximise: rings, ha, qed, dc  (no docking used in selection)
    def dom(a, b):
        va = np.array([a["rings"], a["ha"], a["qed"], a.get("dc") or 0.0])
        vb = np.array([b["rings"], b["ha"], b["qed"], b.get("dc") or 0.0])
        return np.all(va >= vb) and np.any(va > vb)
    front = [x for x in items if not any(dom(y, x) for y in items if y is not x)]
    front.sort(key=lambda x: -(x["qed"] + 0.1 * x["rings"]))
    if len(front) >= k:
        return front[:k]
    rest = [x for x in items if x not in front]
    rest.sort(key=lambda x: -(x["qed"] + 0.1 * x["rings"]))
    return (front + rest)[:k]


def pick_constrained(items, k, ha_lo=22, ha_hi=34, logp_lo=1.0, logp_hi=4.5):
    pool = [x for x in items if ha_lo <= x["ha"] <= ha_hi and logp_lo <= x["logp"] <= logp_hi]
    if len(pool) < k:
        pool = items
    return pick_weighted(pool, k, {"rings": 1, "ha": 0.5, "qed": 2, "dc": 1})


def pick_mmr_pareto(items, k):
    front = pick_pareto(items, min(len(items), k * 3))
    return pick_mmr(front, k, lam=0.4)


def evaluate(by, ref, picker, k, seeds=3):
    out = []
    for s in range(seeds):
        vs, ha, qed, div, logps, has = [], [], [], [], [], []
        for row, items in by.items():
            if row not in ref or len(items) < k:
                continue
            sel = picker(items, k, seed=s)
            v = np.array([x["vina"] for x in sel])
            vs.extend(v.tolist())
            ha.append(float(np.mean(v < ref[row])))
            qed.extend([x["qed"] for x in sel])
            logps.extend([x["logp"] for x in sel])
            has.extend([x["ha"] for x in sel])
            if len(sel) > 1:
                sims = [DataStructs.TanimotoSimilarity(a["fp"], b["fp"])
                        for i, a in enumerate(sel) for b in sel[i + 1:]]
                div.append(1 - float(np.mean(sims)))
        out.append({"vina": float(np.mean(vs)), "high_aff": float(np.mean(ha)),
                    "qed": float(np.mean(qed)), "div": float(np.mean(div)) if div else None,
                    "logp": float(np.mean(logps)), "ha": float(np.mean(has))})
    agg = {k2: float(np.mean([o[k2] for o in out])) for k2 in out[0]}
    agg["std_high_aff"] = float(np.std([o["high_aff"] for o in out]))
    agg["n_molecules"] = int(sum(len(v) for v in by.values()) * 0 + k * len(
        [r for r in by if r in ref and len(by[r]) >= k]))
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    by = load_items()
    ref = {int(k): v["ref_vina"] for k, v in json.loads((W / "dev_docking/index.json").read_text()).items()}
    print(f"pockets {len(by)} | docked molecules {sum(len(v) for v in by.values())}")

    variants = {
        "weighted(1,1,1,1)":   lambda it, k, seed: pick_weighted(it, k, {"rings": 1, "ha": 1, "qed": 1, "dc": 1}),
        "weighted_qed2":       lambda it, k, seed: pick_weighted(it, k, {"rings": 1, "ha": 0.5, "qed": 2, "dc": 1}),
        "weighted_lowHA":      lambda it, k, seed: pick_weighted(it, k, {"rings": 1, "ha": 0.3, "qed": 1.5, "dc": 1}),
        "mmr(0.5)":            lambda it, k, seed: pick_mmr(it, k, 0.5),
        "mmr(0.3)":            lambda it, k, seed: pick_mmr(it, k, 0.3),
        "pareto":              lambda it, k, seed: pick_pareto(it, k),
        "constrained":         lambda it, k, seed: pick_constrained(it, k),
        "mmr+pareto":          lambda it, k, seed: pick_mmr_pareto(it, k),
        "random":              lambda it, k, seed: [it[i] for i in
                                                    np.random.RandomState(seed * 100 + len(it)).choice(len(it), k, replace=False)],
    }

    print(f"\n{'variant':>20} {'Vina':>8} {'HighAff':>8} {'QED':>7} {'div':>6} {'LogP':>6} {'HA':>5}")
    res = {}
    for name, fn in variants.items():
        r = evaluate(by, ref, fn, args.k)
        res[name] = r
        print(f"{name:>20} {r['vina']:8.3f} {r['high_aff']:8.3f} {r['qed']:7.3f} "
              f"{(r['div'] or 0):6.3f} {r['logp']:6.2f} {r['ha']:5.1f}")
    json.dump(res, open(W / "pamol_results/V2_docking_guided/metrics/v2_multiobjective_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()
